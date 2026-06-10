import MLX
import MLXNN

/// Stride-2 downsampling convolution that converts 25 Hz → 12.5 Hz.
///
/// Conv1d(512→512, k=4, s=2, bias=false, pad_mode=replicate)
/// Uses replicate (edge) padding on the left side only (causal).
///
/// Weight key: `downsample.conv.weight`
///
/// Note: We store Conv1d directly (not wrapped in CausalConv1d) so the
/// weight key path is `conv.weight` — matching the safetensors layout.
final class StrideDownsample: Module {
    @ModuleInfo(key: "conv") var conv: Conv1d

    /// Left-side causal padding amount: effective_kernel - stride = (4-1)*1+1 - 2 = 2
    let kernelSize: Int
    let stride: Int
    let causalPadding: Int

    init(config: MimiEncoderConfiguration) {
        self.kernelSize = 4
        self.stride = 2
        self.causalPadding = kernelSize - stride  // 2

        self._conv.wrappedValue = Conv1d(
            inputChannels: config.hiddenSize,
            outputChannels: config.hiddenSize,
            kernelSize: kernelSize,
            stride: stride,
            padding: 0,
            bias: false
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // x: [B, T, C]
        // Calculate extra right padding for inputs that don't divide evenly by stride
        let inputLength = x.dim(1)
        let extraPadding: Int
        if stride > 1 {
            let outputLength = (inputLength + stride - 1) / stride
            let effectiveKernel = kernelSize  // dilation=1
            let neededInput = (outputLength - 1) * stride + effectiveKernel
            extraPadding = max(0, neededInput - inputLength - causalPadding)
        } else {
            extraPadding = 0
        }

        let padded = replicatePad(x, left: causalPadding, right: extraPadding)
        return conv(padded)
    }

    /// Replicate (edge) padding: repeats the first/last values along time axis.
    private func replicatePad(_ x: MLXArray, left: Int, right: Int) -> MLXArray {
        var result = x
        if left > 0 {
            let firstSlice = x[0..., 0..<1, 0...]  // [B, 1, C]
            let leftPad = MLX.repeated(firstSlice, count: left, axis: 1)
            result = MLX.concatenated([leftPad, result], axis: 1)
        }
        if right > 0 {
            let lastSlice = x[0..., (x.dim(1) - 1)..<x.dim(1), 0...]
            let rightPad = MLX.repeated(lastSlice, count: right, axis: 1)
            result = MLX.concatenated([result, rightPad], axis: 1)
        }
        return result
    }
}

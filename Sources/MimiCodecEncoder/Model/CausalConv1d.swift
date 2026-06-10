import MLX
import MLXNN

/// A 1D convolution with left-only causal padding.
///
/// All convolutions in the Mimi/SEANet encoder use causal (left-only) padding
/// to ensure no future information leaks. The padding is computed as:
///
///     effective_kernel = (kernel_size - 1) * dilation + 1
///     padding_total = effective_kernel - stride
///
/// The entire `padding_total` is applied on the left side (causal). An optional
/// `extra_padding` of 1 is added on the right when the input length does not
/// divide evenly by the stride.
///
/// Weight key structure: The inner Conv1d is stored as `conv`, so weight keys
/// are `conv.weight` and `conv.bias` relative to this module.
final class CausalConv1d: Module, UnaryLayer {
    let conv: Conv1d
    let kernelSize: Int
    let stride: Int
    let dilation: Int
    let causalPadMode: CausalPadMode

    enum CausalPadMode: Sendable {
        case constant    // Zero padding
        case replicate   // Edge replication
    }

    init(
        inputChannels: Int,
        outputChannels: Int,
        kernelSize: Int,
        stride: Int = 1,
        dilation: Int = 1,
        bias: Bool = true,
        padMode: CausalPadMode = .constant
    ) {
        self.kernelSize = kernelSize
        self.stride = stride
        self.dilation = dilation
        self.causalPadMode = padMode

        // Create underlying Conv1d with NO built-in padding — we handle it manually
        self.conv = Conv1d(
            inputChannels: inputChannels,
            outputChannels: outputChannels,
            kernelSize: kernelSize,
            stride: stride,
            padding: 0,
            dilation: dilation,
            bias: bias
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // x shape: [B, T, C] (channels-last in MLX)
        let effectiveKernel = (kernelSize - 1) * dilation + 1
        let paddingTotal = effectiveKernel - stride

        // Calculate extra padding for inputs that don't divide evenly
        let inputLength = x.dim(1)
        let extraPadding: Int
        if stride > 1 {
            // Ensure output length = ceil(input_length / stride)
            let outputLength = (inputLength + stride - 1) / stride
            let neededInput = (outputLength - 1) * stride + effectiveKernel
            extraPadding = max(0, neededInput - inputLength - paddingTotal)
        } else {
            extraPadding = 0
        }

        // Apply causal padding: all on the left, extra on the right
        let padded: MLXArray
        if paddingTotal > 0 || extraPadding > 0 {
            switch causalPadMode {
            case .constant:
                let widths: [IntOrPair] = [[0, 0], [paddingTotal, extraPadding], [0, 0]]
                padded = MLX.padded(x, widths: widths)
            case .replicate:
                padded = replicatePad(x, left: paddingTotal, right: extraPadding)
            }
        } else {
            padded = x
        }

        return conv(padded)
    }

    /// Replicate (edge) padding: repeats the first/last values.
    private func replicatePad(_ x: MLXArray, left: Int, right: Int) -> MLXArray {
        // x: [B, T, C]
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

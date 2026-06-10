import Foundation
import MLX
import MLXNN

/// The SEANet convolutional encoder from the Mimi architecture.
///
/// Processes raw audio through 15 sequential layers:
///   - Initial conv: Conv1d(1→64, k=7, s=1)
///   - 4 downsample stages, each containing:
///     - ResnetBlock(D, k=3, dilation=[1,1])
///     - ELU activation (no parameters)
///     - Strided Conv1d(D→2D, k=2*stride, s=stride) — downsamples
///   - Final conv: Conv1d(1024→512, k=3, s=1)
///
/// Total downsampling: 4 × 5 × 6 × 8 = 960× → 25 Hz at 24 kHz input.
///
/// Weight key prefix: `encoder.layers.{0,1,3,4,6,7,9,10,12,14}`
/// (indices 2, 5, 8, 11, 13 are ELU activations with no parameters)
final class SEANetEncoder: Module {
    @ModuleInfo(key: "layers") var layers: [UnaryLayer]

    init(config: MimiEncoderConfiguration) {
        let ratios = config.encodingRatios  // [4, 5, 6, 8]
        var channels = config.numFilters    // 64
        var layerList: [UnaryLayer] = []

        // Layer 0: Initial convolution — Conv1d(1→64, k=7, s=1, causal)
        layerList.append(CausalConv1d(
            inputChannels: config.audioChannels,
            outputChannels: channels,
            kernelSize: config.kernelSize
        ))

        // Downsample stages
        for ratio in ratios {
            let nextChannels = channels * 2

            // ResnetBlock — maintains channel dimension
            for j in 0..<config.numResidualLayers {
                let dilation = Int(Foundation.pow(Double(config.dilationGrowthRate), Double(j)))
                layerList.append(MimiResnetBlock(
                    dim: channels,
                    kernelSize: config.residualKernelSize,
                    dilations: [dilation, 1],
                    compress: config.compress
                ))
            }

            // ELU activation (no parameters)
            layerList.append(ELUModule())

            // Strided downsampling convolution
            // kernel_size = 2 * stride (from the Mimi convention)
            layerList.append(CausalConv1d(
                inputChannels: channels,
                outputChannels: nextChannels,
                kernelSize: ratio * 2,
                stride: ratio
            ))

            channels = nextChannels
        }

        // After 4 stages: channels = 64 * 16 = 1024

        // Layer 13: ELU (no parameters)
        layerList.append(ELUModule())

        // Layer 14: Final convolution — Conv1d(1024→512, k=3, s=1, causal)
        layerList.append(CausalConv1d(
            inputChannels: channels,
            outputChannels: config.hiddenSize,
            kernelSize: config.lastKernelSize
        ))

        self._layers.wrappedValue = layerList
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // x: [B, T, 1] (channels-last: mono audio)
        var h = x
        for layer in layers {
            h = layer(h)
        }
        // Output: [B, T/960, 512]
        return h
    }
}

/// ELU activation as a Module for inclusion in layer lists.
final class ELUModule: Module, UnaryLayer {
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        elu(x)
    }
}

import MLX
import MLXNN

/// A residual block used in the SEANet encoder.
///
/// Architecture:
///     input (dim=D)
///       ├→ ELU → CausalConv1d(D → D/compress, k=residualKernel, dilation) → ELU → CausalConv1d(D/compress → D, k=1)
///       └→ Identity (no shortcut conv since in_channels == out_channels)
///       → sum → output
///
/// The bottleneck reduces channels by `compress` (default 2), processes with
/// a dilated convolution for multi-scale receptive field, then projects back.
///
/// Weight key structure: `block.{0,1,2,3}` where indices 0,2 are padding
/// placeholders (no weights) and 1,3 hold the CausalConv1d modules.
final class MimiResnetBlock: Module, UnaryLayer {
    /// Indexed module list matching weight keys `block.0`, `block.1`, `block.2`, `block.3`.
    /// Only indices 1 and 3 have learnable weights (CausalConv1d).
    @ModuleInfo(key: "block") var block: [UnaryLayer]

    init(
        dim: Int,
        kernelSize: Int = 3,
        dilations: [Int] = [1, 1],
        compress: Int = 2
    ) {
        let hiddenDim = dim / compress

        let conv1 = CausalConv1d(
            inputChannels: dim,
            outputChannels: hiddenDim,
            kernelSize: kernelSize,
            dilation: dilations[0]
        )
        let conv2 = CausalConv1d(
            inputChannels: hiddenDim,
            outputChannels: dim,
            kernelSize: 1,
            dilation: dilations.count > 1 ? dilations[1] : 1
        )

        // Indexed array to match weight key paths: block.1.conv.weight, block.3.conv.weight
        self._block.wrappedValue = [PlaceholderModule(), conv1, PlaceholderModule(), conv2]
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // x: [B, T, C]
        let conv1 = block[1] as! CausalConv1d
        let conv2 = block[3] as! CausalConv1d

        var h = elu(x)
        h = conv1(h)
        h = elu(h)
        h = conv2(h)

        return x + h  // Residual connection (identity shortcut)
    }
}

/// Placeholder module to maintain correct key indexing in module arrays.
final class PlaceholderModule: Module, UnaryLayer {
    func callAsFunction(_ x: MLXArray) -> MLXArray { x }
}

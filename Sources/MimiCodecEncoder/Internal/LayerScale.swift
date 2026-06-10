import MLX
import MLXNN

/// Learnable diagonal scaling applied after attention and MLP blocks.
///
/// Multiplies the input element-wise by a learnable scale vector,
/// initialized to a small value (default 0.01) for training stability.
///
/// Weight key: `self_attn_layer_scale.scale` or `mlp_layer_scale.scale`
final class LayerScale: Module {
    @ParameterInfo(key: "scale") var scale: MLXArray

    init(dim: Int, initialScale: Float = 0.01) {
        self._scale.wrappedValue = MLXArray.full([dim], values: MLXArray(initialScale))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x * scale
    }
}

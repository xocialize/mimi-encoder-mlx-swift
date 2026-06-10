import MLX
import MLXNN

/// 8-layer causal Transformer bottleneck for the Mimi encoder.
///
/// Processes features from the SEANet encoder at 25 Hz (post-convolutional),
/// adding contextual modeling via sliding-window self-attention with RoPE.
///
/// Input:  [B, T, 512] (channels-last, from SEANet encoder)
/// Output: [B, T, 512] (same shape, contextually enriched)
///
/// Weight prefix: `encoder_transformer.layers.{0..7}`
final class EncoderTransformer: Module {
    @ModuleInfo(key: "layers") var layers: [EncoderTransformerLayer]

    let config: MimiEncoderConfiguration

    init(config: MimiEncoderConfiguration) {
        self.config = config
        self._layers.wrappedValue = (0..<config.numHiddenLayers).map { _ in
            EncoderTransformerLayer(config: config)
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // x: [B, T, 512]
        let seqLen = x.dim(1)

        // Pre-compute RoPE frequencies for the full sequence
        let (cos, sin) = RoPE.frequencies(
            seqLen: seqLen,
            headDim: config.headDim,
            theta: config.ropeTheta,
            dtype: x.dtype
        )

        var h = x
        for layer in layers {
            h = layer(h, cos: cos, sin: sin)
        }
        return h
    }
}

import MLX
import MLXFast
import MLXNN

/// A single Transformer layer for the Mimi encoder.
///
/// Architecture:
///     x + self_attn_layer_scale(attention(input_layernorm(x)))
///     x + mlp_layer_scale(mlp(post_attention_layernorm(x)))
///
/// Uses pre-norm (LayerNorm before each sub-layer), RoPE position encoding,
/// sliding-window causal attention, GELU activation in MLP, and LayerScale.
final class EncoderTransformerLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: SlidingWindowAttention
    @ModuleInfo(key: "self_attn_layer_scale") var selfAttnLayerScale: LayerScale
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: TransformerMLP
    @ModuleInfo(key: "mlp_layer_scale") var mlpLayerScale: LayerScale

    init(config: MimiEncoderConfiguration) {
        self._inputLayernorm.wrappedValue = LayerNorm(
            dimensions: config.hiddenSize,
            eps: config.normEps
        )
        self._selfAttn.wrappedValue = SlidingWindowAttention(config: config)
        self._selfAttnLayerScale.wrappedValue = LayerScale(
            dim: config.hiddenSize,
            initialScale: config.layerScaleInitialScale
        )
        self._postAttentionLayernorm.wrappedValue = LayerNorm(
            dimensions: config.hiddenSize,
            eps: config.normEps
        )
        self._mlp.wrappedValue = TransformerMLP(config: config)
        self._mlpLayerScale.wrappedValue = LayerScale(
            dim: config.hiddenSize,
            initialScale: config.layerScaleInitialScale
        )
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        // Self-attention with pre-norm
        var h = inputLayernorm(x)
        h = selfAttn(h, cos: cos, sin: sin)
        h = selfAttnLayerScale(h)
        var out = x + h

        // MLP with pre-norm
        h = postAttentionLayernorm(out)
        h = mlp(h)
        h = mlpLayerScale(h)
        out = out + h

        return out
    }
}

/// Multi-head attention with sliding-window causal masking and RoPE.
final class SlidingWindowAttention: Module {
    let numHeads: Int
    let headDim: Int
    let slidingWindow: Int

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(config: MimiEncoderConfiguration) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.headDim
        self.slidingWindow = config.slidingWindow

        let hiddenSize = config.hiddenSize
        self._qProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._kProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._vProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._oProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let (B, T, _) = (x.dim(0), x.dim(1), x.dim(2))

        // Project to Q, K, V: [B, T, H*D]
        var q = qProj(x)
        var k = kProj(x)
        let v = vProj(x)

        // Reshape to [B, T, H, D]
        q = q.reshaped([B, T, numHeads, headDim])
        k = k.reshaped([B, T, numHeads, headDim])
        let vReshaped = v.reshaped([B, T, numHeads, headDim])

        // Apply RoPE
        q = RoPE.apply(q, cos: cos, sin: sin)
        k = RoPE.apply(k, cos: cos, sin: sin)

        // Transpose to [B, H, T, D] for attention computation
        let qT = q.transposed(0, 2, 1, 3)
        let kT = k.transposed(0, 2, 1, 3)
        let vT = vReshaped.transposed(0, 2, 1, 3)

        // Scaled dot-product attention with causal sliding-window mask
        let scale = Float(1.0) / Float(headDim).squareRoot()
        var scores = MLX.matmul(qT, kT.transposed(0, 1, 3, 2)) * MLXArray(scale)

        // Create causal sliding-window mask
        let mask = createCausalSlidingWindowMask(seqLen: T)
        scores = scores + mask

        let weights = MLX.softmax(scores, axis: -1)
        var output = MLX.matmul(weights, vT)  // [B, H, T, D]

        // Transpose back and reshape: [B, T, H*D]
        output = output.transposed(0, 2, 1, 3).reshaped([B, T, numHeads * headDim])

        return oProj(output)
    }

    /// Create a combined causal + sliding-window attention mask.
    ///
    /// Returns a mask of shape `[1, 1, T, T]` with 0 for allowed positions
    /// and -inf for masked positions. A position i can attend to position j
    /// only if j <= i (causal) and i - j < slidingWindow.
    private func createCausalSlidingWindowMask(seqLen: Int) -> MLXArray {
        let positions = MLXArray(0..<Int32(seqLen))  // [T]
        let rowPos = positions.reshaped([seqLen, 1])
        let colPos = positions.reshaped([1, seqLen])

        // Causal: allow j <= i
        let causal = colPos .> rowPos

        // Sliding window: allow i - j < window
        let distance = rowPos - colPos
        let outsideWindow = distance .>= MLXArray(Int32(slidingWindow))

        // Combine: mask where either causal or outside window
        let masked = logicalOr(causal, outsideWindow)
        let maskValues = which(masked, MLXArray(Float(-1e9)), MLXArray(Float(0)))

        return maskValues.reshaped([1, 1, seqLen, seqLen])
    }
}

/// Feed-forward MLP block for the encoder Transformer.
///
/// Architecture: Linear(hidden→intermediate, no bias) → GELU → Linear(intermediate→hidden, no bias)
final class TransformerMLP: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(config: MimiEncoderConfiguration) {
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(gelu(fc1(x)))
    }
}

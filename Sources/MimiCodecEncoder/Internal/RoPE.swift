import MLX

/// Rotary Position Embedding (RoPE) for the encoder Transformer.
///
/// Applies rotary embeddings to query and key tensors using the standard
/// sinusoidal formulation with base theta (default 10,000).
enum RoPE {
    /// Compute RoPE frequencies for the given sequence length.
    ///
    /// Returns cos and sin arrays of shape `[1, seqLen, 1, headDim]`
    /// for broadcasting with `[B, T, H, D]` tensors.
    static func frequencies(
        seqLen: Int,
        headDim: Int,
        theta: Float = 10000.0,
        dtype: DType = .float32
    ) -> (cos: MLXArray, sin: MLXArray) {
        let halfDim = headDim / 2

        // Frequency bands: theta^(-2i/d) for i in 0..<halfDim
        let freqExponent = MLXArray(stride(from: Float(0), to: Float(halfDim), by: 1))
            * (-2.0 / Float(headDim))
        let freqs = MLX.pow(MLXArray(theta), freqExponent)  // [halfDim]

        // Position indices
        let positions = MLXArray(stride(from: Float(0), to: Float(seqLen), by: 1))  // [seqLen]

        // Outer product: [seqLen, halfDim]
        let angles = MLX.outer(positions, freqs)

        // Duplicate for full head_dim: [seqLen, headDim]
        let fullAngles = MLX.concatenated([angles, angles], axis: -1)

        let cosValues = MLX.cos(fullAngles).asType(dtype)
        let sinValues = MLX.sin(fullAngles).asType(dtype)

        // Reshape to [1, seqLen, 1, headDim] for broadcasting
        return (
            cos: cosValues.reshaped([1, seqLen, 1, headDim]),
            sin: sinValues.reshaped([1, seqLen, 1, headDim])
        )
    }

    /// Apply rotary embedding to a tensor.
    ///
    /// - Parameters:
    ///   - x: Input tensor of shape `[B, T, H, D]`
    ///   - cos: Cosine frequencies `[1, T, 1, D]`
    ///   - sin: Sine frequencies `[1, T, 1, D]`
    /// - Returns: Rotated tensor of same shape.
    static func apply(
        _ x: MLXArray,
        cos: MLXArray,
        sin: MLXArray
    ) -> MLXArray {
        let halfDim = x.dim(-1) / 2

        // Split into two halves and rotate
        let x1 = x[0..., 0..., 0..., ..<halfDim]
        let x2 = x[0..., 0..., 0..., halfDim...]

        // Construct rotated version: [-x2, x1]
        let rotated = MLX.concatenated([MLX.negative(x2), x1], axis: -1)

        return x * cos + rotated * sin
    }
}

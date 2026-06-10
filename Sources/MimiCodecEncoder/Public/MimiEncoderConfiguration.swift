import Foundation

/// Configuration for the Mimi/SEANet codec encoder, derived from
/// the Qwen3-TTS-Tokenizer-12Hz encoder_config.
public struct MimiEncoderConfiguration: Sendable {
    /// Number of audio input channels (mono = 1).
    public let audioChannels: Int
    /// Base channel count for the convolutional encoder.
    public let numFilters: Int
    /// Upsampling ratios (reversed for encoding: [4, 5, 6, 8]).
    public let upsamplingRatios: [Int]
    /// Kernel size for the initial convolution.
    public let kernelSize: Int
    /// Kernel size for the final convolution.
    public let lastKernelSize: Int
    /// Kernel size for residual block convolutions.
    public let residualKernelSize: Int
    /// Dilation growth rate for residual blocks.
    public let dilationGrowthRate: Int
    /// Number of residual layers per stage.
    public let numResidualLayers: Int
    /// Channel compression factor in residual blocks (D → D/compress).
    public let compress: Int
    /// Hidden dimension of the Transformer and encoder output.
    public let hiddenSize: Int
    /// Number of Transformer layers.
    public let numHiddenLayers: Int
    /// Number of attention heads.
    public let numAttentionHeads: Int
    /// Number of KV heads (full MHA when equal to numAttentionHeads).
    public let numKeyValueHeads: Int
    /// Dimension per attention head.
    public let headDim: Int
    /// Intermediate size for Transformer MLP.
    public let intermediateSize: Int
    /// RoPE theta for position encoding.
    public let ropeTheta: Float
    /// Sliding window size for attention.
    public let slidingWindow: Int
    /// Initial scale for LayerScale.
    public let layerScaleInitialScale: Float
    /// LayerNorm / norm epsilon.
    public let normEps: Float
    /// Padding mode for causal convolutions.
    public let padMode: String
    /// Whether to use causal convolutions.
    public let useCausalConv: Bool
    /// Codebook dimension for RVQ.
    public let codebookDim: Int
    /// Number of entries per codebook.
    public let codebookSize: Int
    /// Total number of quantizer layers stored in weights.
    public let numQuantizers: Int
    /// Number of semantic quantizer layers.
    public let numSemanticQuantizers: Int
    /// Number of valid quantizer layers used at inference.
    public let numValidQuantizers: Int
    /// Input sample rate.
    public let samplingRate: Int

    /// Default configuration matching Qwen3-TTS-Tokenizer-12Hz encoder_config.
    public static let qwen3TTS12Hz = MimiEncoderConfiguration(
        audioChannels: 1,
        numFilters: 64,
        upsamplingRatios: [8, 6, 5, 4],
        kernelSize: 7,
        lastKernelSize: 3,
        residualKernelSize: 3,
        dilationGrowthRate: 2,
        numResidualLayers: 1,
        compress: 2,
        hiddenSize: 512,
        numHiddenLayers: 8,
        numAttentionHeads: 8,
        numKeyValueHeads: 8,
        headDim: 64,
        intermediateSize: 2048,
        ropeTheta: 10000.0,
        slidingWindow: 250,
        layerScaleInitialScale: 0.01,
        normEps: 1e-5,
        padMode: "constant",
        useCausalConv: true,
        codebookDim: 256,
        codebookSize: 2048,
        numQuantizers: 32,
        numSemanticQuantizers: 1,
        numValidQuantizers: 16,
        samplingRate: 24000
    )

    /// Encoding ratios (reversed upsampling ratios) for downsampling.
    public var encodingRatios: [Int] {
        upsamplingRatios.reversed()
    }

    /// Total convolutional downsampling factor (product of encoding ratios).
    public var convDownsampleFactor: Int {
        encodingRatios.reduce(1, *)
    }

    /// Total downsampling factor including the stride-2 downsample.
    public var totalDownsampleFactor: Int {
        convDownsampleFactor * 2
    }

    /// Output frame rate in Hz.
    public var frameRate: Float {
        Float(samplingRate) / Float(totalDownsampleFactor)
    }
}

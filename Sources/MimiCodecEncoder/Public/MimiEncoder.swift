import Foundation
import MLX
import MLXNN

/// Mimi/SEANet codec encoder for Qwen3-TTS.
///
/// Converts raw 24 kHz mono audio into 16-codebook RVQ tokens at 12.5 Hz.
///
/// Pipeline:
///   1. SEANet convolutional encoder (15 layers, 960× downsample → 25 Hz)
///   2. 8-layer causal Transformer bottleneck (sliding window, RoPE)
///   3. Stride-2 convolution downsample (25 Hz → 12.5 Hz)
///   4. Split RVQ quantizer (1 semantic + 15 acoustic codebooks)
///
/// Usage:
/// ```swift
/// let encoder = MimiEncoder(config: .qwen3TTS12Hz)
/// try encoder.loadWeights(from: weightsURL)
/// let codes = encoder.encode(audio: audioArray)  // [16, T]
/// ```
public final class MimiEncoder: Module, @unchecked Sendable {
    let config: MimiEncoderConfiguration
    let seanetEncoder: SEANetEncoder
    let encoderTransformer: EncoderTransformer
    let downsample: StrideDownsample
    let quantizer: SplitRVQ

    /// Create a new encoder with the given configuration.
    public init(config: MimiEncoderConfiguration = .qwen3TTS12Hz) {
        self.config = config
        self.seanetEncoder = SEANetEncoder(config: config)
        self.encoderTransformer = EncoderTransformer(config: config)
        self.downsample = StrideDownsample(config: config)
        self.quantizer = SplitRVQ(config: config)
    }

    /// Load pre-converted weights from a safetensors file.
    ///
    /// The weights must be prepared using `convert_encoder_weights.py`:
    /// - Conv1d weights transposed from PyTorch [O,I,K] to MLX [O,K,I]
    /// - EMA codebook embeddings normalized (embed_sum / cluster_usage)
    /// - Only encoder-relevant keys extracted
    ///
    /// - Parameter url: Path to the converted `encoder.safetensors` file.
    public func loadWeights(from url: URL) throws {
        try WeightLoader.load(
            from: url,
            encoder: seanetEncoder,
            transformer: encoderTransformer,
            downsample: downsample,
            quantizer: quantizer
        )
    }

    /// Encode raw audio to 16-codebook RVQ token indices.
    ///
    /// - Parameter audio: Mono audio samples as `[T]` or `[1, T]` float array,
    ///   at the configured sample rate (default 24 kHz). Values should be
    ///   normalized to [-1, 1].
    /// - Returns: Codebook indices of shape `[16, T_encoded]` where
    ///   `T_encoded = ceil(T / totalDownsampleFactor)`. Each row contains
    ///   indices for one codebook (0 = semantic, 1-15 = acoustic).
    public func encode(audio: MLXArray) -> MLXArray {
        // Ensure [B, T, C] shape for channels-last processing
        var x = audio
        if x.ndim == 1 {
            // [T] → [1, T, 1]
            x = x.reshaped([1, -1, 1])
        } else if x.ndim == 2 {
            // [B, T] → [B, T, 1]
            x = x.expandedDimensions(axis: -1)
        }

        // Stage 1: SEANet convolutional encoder → [B, T/960, 512]
        var features = seanetEncoder(x)

        // Stage 2: Transformer bottleneck → [B, T/960, 512]
        features = encoderTransformer(features)

        // Stage 3: Stride-2 downsample → [B, T/1920, 512]
        features = downsample(features)

        // Stage 4: Split RVQ quantization → [B, 16, T/1920]
        let codes = quantizer.encode(features)

        // Remove batch dimension if input was unbatched
        if audio.ndim <= 2 {
            return codes.squeezed(axis: 0)  // [16, T_encoded]
        }
        return codes
    }

    /// Compute the expected number of output frames for a given input length.
    ///
    /// - Parameter inputSamples: Number of audio samples.
    /// - Returns: Number of output frames at 12.5 Hz.
    public func outputFrames(for inputSamples: Int) -> Int {
        // Convolutional downsampling preserves ceil division
        var length = inputSamples
        for ratio in config.encodingRatios {
            length = (length + ratio - 1) / ratio
        }
        // Stride-2 downsample
        length = (length + 1) / 2
        return length
    }
}

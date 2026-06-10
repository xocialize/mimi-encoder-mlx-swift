import Testing
import MLX
import MLXNN
@testable import MimiCodecEncoder

@Suite("Mimi Codec Encoder Tests")
struct MimiCodecEncoderTests {

    // MARK: - Configuration Tests

    @Test func configurationDefaults() {
        let config = MimiEncoderConfiguration.qwen3TTS12Hz
        #expect(config.audioChannels == 1)
        #expect(config.numFilters == 64)
        #expect(config.encodingRatios == [4, 5, 6, 8])
        #expect(config.convDownsampleFactor == 960)
        #expect(config.totalDownsampleFactor == 1920)
        #expect(config.frameRate == 12.5)
        #expect(config.hiddenSize == 512)
        #expect(config.codebookSize == 2048)
        #expect(config.codebookDim == 256)
        #expect(config.numValidQuantizers == 16)
    }

    // MARK: - CausalConv1d Tests

    @Test func causalConv1dOutputShape() {
        let conv = CausalConv1d(
            inputChannels: 1,
            outputChannels: 64,
            kernelSize: 7,
            stride: 1
        )
        // Input: [1, 100, 1] (batch=1, time=100, channels=1)
        let input = MLXArray.zeros([1, 100, 1])
        let output = conv(input)
        // Causal conv with stride=1 should preserve temporal dimension
        #expect(output.dim(0) == 1)
        #expect(output.dim(1) == 100)
        #expect(output.dim(2) == 64)
    }

    @Test func causalConv1dWithStrideOutputShape() {
        // Stride-4 downsample: [1, 100, 64] → [1, 25, 128]
        let conv = CausalConv1d(
            inputChannels: 64,
            outputChannels: 128,
            kernelSize: 8,
            stride: 4
        )
        let input = MLXArray.zeros([1, 100, 64])
        let output = conv(input)
        #expect(output.dim(0) == 1)
        #expect(output.dim(1) == 25)  // 100 / 4 = 25
        #expect(output.dim(2) == 128)
    }

    @Test func causalConv1dWithDilationOutputShape() {
        let conv = CausalConv1d(
            inputChannels: 64,
            outputChannels: 32,
            kernelSize: 3,
            dilation: 2
        )
        let input = MLXArray.zeros([1, 50, 64])
        let output = conv(input)
        // Dilated causal conv with stride=1 preserves temporal dimension
        #expect(output.dim(1) == 50)
        #expect(output.dim(2) == 32)
    }

    // MARK: - MimiResnetBlock Tests

    @Test func resnetBlockPreservesShape() {
        let block = MimiResnetBlock(
            dim: 64,
            kernelSize: 3,
            dilations: [1, 1],
            compress: 2
        )
        let input = MLXArray.zeros([1, 50, 64])
        let output = block(input)
        #expect(output.shape == input.shape)
    }

    // MARK: - SEANet Encoder Tests

    @Test func seanetEncoderOutputShape() {
        let config = MimiEncoderConfiguration.qwen3TTS12Hz
        let encoder = SEANetEncoder(config: config)

        // 1 second of 24kHz mono audio
        let numSamples = 24000
        let input = MLXArray.zeros([1, numSamples, 1])
        let output = encoder(input)

        // Expected: 24000 / 960 = 25 frames at 25 Hz
        #expect(output.dim(0) == 1)
        #expect(output.dim(1) == 25)
        #expect(output.dim(2) == 512)
    }

    // MARK: - RVQ Tests

    @Test func vqCodebookEncode() {
        let codebook = VQCodebook(size: 4, dim: 3)

        // Set known codebook values via the nested codebook.embed path
        let embedData: [Float] = [
            1, 0, 0,  // entry 0
            0, 1, 0,  // entry 1
            0, 0, 1,  // entry 2
            1, 1, 1,  // entry 3
        ]
        let embedArray = MLXArray(embedData, [4, 3])

        // Update via nested module path: codebook → embed
        codebook.update(parameters: ModuleParameters.unflattened([
            "codebook.embed": embedArray
        ]))
        MLX.eval(codebook.parameters())

        // Query closest to entry 1 (0, 1, 0)
        let queryData: [Float] = [0.1, 0.9, 0.1]
        let query = MLXArray(queryData, [1, 1, 3])  // [1, 1, 3]
        let codes = codebook.encode(query)
        #expect(codes.dim(0) == 1)
        #expect(codes.dim(1) == 1)

        let codeValue = codes[0, 0].item(Int32.self)
        #expect(codeValue == 1)  // Closest to [0, 1, 0]
    }

    // MARK: - Output Frame Calculation

    @Test func outputFrameCalculation() {
        let encoder = MimiEncoder(config: .qwen3TTS12Hz)

        // 1 second at 24kHz = 24000 samples
        let frames = encoder.outputFrames(for: 24000)
        // 24000 / 1920 = 12.5 → ceil = 13
        #expect(frames == 13)

        // 2 seconds = 48000 samples
        let frames2 = encoder.outputFrames(for: 48000)
        #expect(frames2 == 25)
    }
}

import Foundation
import MLX
import MLXNN

/// Loads converted encoder weights from a safetensors file.
///
/// The weights must be pre-converted using `convert_encoder_weights.py`,
/// which extracts encoder-only weights, normalizes EMA codebook embeddings,
/// and transposes Conv1d weights to MLX layout.
enum WeightLoader {

    /// Load encoder weights from a safetensors file into the model modules.
    ///
    /// - Parameters:
    ///   - url: Path to the converted `encoder.safetensors` file.
    ///   - encoder: The SEANet convolutional encoder module.
    ///   - transformer: The 8-layer Transformer bottleneck module.
    ///   - downsample: The stride-2 downsample module.
    ///   - quantizer: The split RVQ quantizer module.
    static func load(
        from url: URL,
        encoder: SEANetEncoder,
        transformer: EncoderTransformer,
        downsample: StrideDownsample,
        quantizer: SplitRVQ
    ) throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw MimiEncoderError.weightsNotFound(path: url.path)
        }

        let arrays = try MLX.loadArrays(url: url)

        // Split weights by prefix
        var encoderWeights: [String: MLXArray] = [:]
        var transformerWeights: [String: MLXArray] = [:]
        var downsampleWeights: [String: MLXArray] = [:]
        var quantizerWeights: [String: MLXArray] = [:]

        for (key, array) in arrays {
            if key.hasPrefix("encoder.") {
                let subKey = String(key.dropFirst("encoder.".count))
                encoderWeights[subKey] = array
            } else if key.hasPrefix("encoder_transformer.") {
                let subKey = String(key.dropFirst("encoder_transformer.".count))
                transformerWeights[subKey] = array
            } else if key.hasPrefix("downsample.") {
                let subKey = String(key.dropFirst("downsample.".count))
                downsampleWeights[subKey] = array
            } else if key.hasPrefix("quantizer.") {
                let subKey = String(key.dropFirst("quantizer.".count))
                quantizerWeights[subKey] = array
            }
        }

        // Apply weights to each module
        try applyWeights(encoderWeights, to: encoder, prefix: "encoder")
        try applyWeights(transformerWeights, to: transformer, prefix: "encoder_transformer")
        try applyWeights(downsampleWeights, to: downsample, prefix: "downsample")
        try applyWeights(quantizerWeights, to: quantizer, prefix: "quantizer")

        // Evaluate all parameters to materialize lazy arrays
        MLX.eval(encoder.parameters())
        MLX.eval(transformer.parameters())
        MLX.eval(downsample.parameters())
        MLX.eval(quantizer.parameters())
    }

    private static func applyWeights(
        _ weights: [String: MLXArray],
        to module: Module,
        prefix: String
    ) throws {
        let parameters = ModuleParameters.unflattened(weights)
        // .all catches both unused safetensors keys AND missing module parameters.
        // .noUnusedKeys only catches extra keys — missing params silently stay zero-initialized.
        #if DEBUG
        try module.update(parameters: parameters, verify: .all)
        #else
        try module.update(parameters: parameters, verify: .noUnusedKeys)
        #endif
    }
}

import MLX
import MLXNN

/// Split Residual Vector Quantizer with 1 semantic + 15 acoustic codebooks.
///
/// The quantizer converts continuous 512-dim features into 16 discrete codebook
/// indices per timestep. It is structurally "split" into:
///   - Semantic path: 1 codebook (WavLM-distilled, captures content)
///   - Acoustic path: 15 codebooks (standard RVQ, refines speaker/spectral detail)
///
/// Each path has its own input_proj (512→256) and output_proj (256→512).
/// Codebooks have 2048 entries of 256 dimensions each.
///
/// Weight prefix: `quantizer.{semantic,acoustic}_residual_vector_quantizer`
final class SplitRVQ: Module {
    @ModuleInfo(key: "semantic_residual_vector_quantizer") var semanticQuantizer: ResidualVectorQuantizer
    @ModuleInfo(key: "acoustic_residual_vector_quantizer") var acousticQuantizer: ResidualVectorQuantizer
    let numSemanticQuantizers: Int
    let numValidQuantizers: Int

    init(config: MimiEncoderConfiguration) {
        self.numSemanticQuantizers = config.numSemanticQuantizers
        // Total valid = 16: 1 semantic + 15 acoustic
        self.numValidQuantizers = config.numValidQuantizers

        self._semanticQuantizer.wrappedValue = ResidualVectorQuantizer(
            inputDim: config.hiddenSize,
            codebookDim: config.codebookDim,
            codebookSize: config.codebookSize,
            numLayers: config.numSemanticQuantizers
        )
        self._acousticQuantizer.wrappedValue = ResidualVectorQuantizer(
            inputDim: config.hiddenSize,
            codebookDim: config.codebookDim,
            codebookSize: config.codebookSize,
            numLayers: numValidQuantizers - numSemanticQuantizers
        )
    }

    /// Encode continuous features to discrete codebook indices.
    ///
    /// - Parameter x: Input features `[B, T, 512]`
    /// - Returns: Codebook indices `[B, numValidQuantizers, T]` (Int32)
    func encode(_ x: MLXArray) -> MLXArray {
        // Semantic quantization
        let (semanticCodes, semanticResidual) = semanticQuantizer.encode(x)

        // Acoustic quantization on the residual
        let (acousticCodes, _) = acousticQuantizer.encode(semanticResidual)

        // Stack: [B, 1, T] + [B, 15, T] → [B, 16, T]
        return MLX.concatenated([semanticCodes, acousticCodes], axis: 1)
    }
}

/// A residual vector quantizer with N codebook layers.
///
/// Each layer performs nearest-neighbor lookup and subtracts the quantized
/// vector from the residual before passing to the next layer.
final class ResidualVectorQuantizer: Module {
    let codebookSize: Int
    let codebookDim: Int

    @ModuleInfo(key: "input_proj") var inputProj: Conv1d
    @ModuleInfo(key: "output_proj") var outputProj: Conv1d
    @ModuleInfo(key: "layers") var layers: [VQCodebook]

    init(inputDim: Int, codebookDim: Int, codebookSize: Int, numLayers: Int) {
        self.codebookSize = codebookSize
        self.codebookDim = codebookDim

        // Projection from input space to codebook space: Conv1d(512→256, k=1)
        self._inputProj.wrappedValue = Conv1d(
            inputChannels: inputDim,
            outputChannels: codebookDim,
            kernelSize: 1,
            bias: false
        )

        // Projection back: Conv1d(256→512, k=1)
        self._outputProj.wrappedValue = Conv1d(
            inputChannels: codebookDim,
            outputChannels: inputDim,
            kernelSize: 1,
            bias: false
        )

        self._layers.wrappedValue = (0..<numLayers).map { _ in
            VQCodebook(size: codebookSize, dim: codebookDim)
        }
    }

    /// Encode input to codebook indices and return the residual.
    ///
    /// - Parameter x: Input `[B, T, inputDim]`
    /// - Returns: (codes `[B, numLayers, T]`, residual `[B, T, inputDim]`)
    func encode(_ x: MLXArray) -> (codes: MLXArray, residual: MLXArray) {
        // Project to codebook dimension
        let projected = inputProj(x)  // [B, T, codebookDim]

        var residual = projected
        var allCodes: [MLXArray] = []

        for layer in layers {
            let codes = layer.encode(residual)     // [B, T]
            let quantized = layer.lookup(codes)     // [B, T, codebookDim]
            residual = residual - quantized
            allCodes.append(codes.expandedDimensions(axis: 1))  // [B, 1, T]
        }

        // Stack codes: [B, numLayers, T]
        let stackedCodes = MLX.concatenated(allCodes, axis: 1)

        // Project residual back to input space for the next quantizer path
        let residualInInputSpace = x - outputProj(projected - residual)

        return (stackedCodes, residualInInputSpace)
    }
}

/// A single vector quantization codebook.
///
/// Weight structure: `codebook.embed` (shape: [codebookSize, codebookDim])
/// Uses a nested `Codebook` child module so the dotted key path resolves correctly.
final class VQCodebook: Module {
    let size: Int
    let dim: Int

    @ModuleInfo(key: "codebook") var codebook: EmbeddingTable

    init(size: Int, dim: Int) {
        self.size = size
        self.dim = dim
        self._codebook.wrappedValue = EmbeddingTable(size: size, dim: dim)
    }

    /// The embedding matrix (convenience accessor).
    var embed: MLXArray { codebook.embed }

    /// Find nearest codebook entry for each position.
    ///
    /// - Parameter x: Input `[B, T, D]`
    /// - Returns: Codebook indices `[B, T]` (Int32)
    func encode(_ x: MLXArray) -> MLXArray {
        // Compute L2 distances: ||x - e||² = ||x||² - 2<x,e> + ||e||²
        let e = embed
        let xNormSq = x.square().sum(axis: -1, keepDims: true)       // [B, T, 1]
        let eNormSq = e.square().sum(axis: -1)                        // [K]
        let dotProduct = MLX.matmul(x, e.T)                           // [B, T, K]

        let distances = xNormSq - 2 * dotProduct + eNormSq             // [B, T, K]

        return distances.argMin(axis: -1).asType(.int32)                // [B, T]
    }

    /// Look up codebook vectors by index.
    ///
    /// - Parameter codes: Indices `[B, T]`
    /// - Returns: Quantized vectors `[B, T, D]`
    func lookup(_ codes: MLXArray) -> MLXArray {
        embed[codes]  // Fancy indexing: [B, T] → [B, T, D]
    }
}

/// Holds the embedding matrix for a codebook.
/// Matches weight key path: `codebook.embed`
final class EmbeddingTable: Module {
    @ParameterInfo(key: "embed") var embed: MLXArray

    init(size: Int, dim: Int) {
        self._embed.wrappedValue = MLXArray.zeros([size, dim])
    }
}

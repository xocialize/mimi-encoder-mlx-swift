import Foundation

/// Errors from the Mimi codec encoder.
public enum MimiEncoderError: Error, CustomStringConvertible {
    case invalidAudioChannels(expected: Int, got: Int)
    case invalidSampleRate(expected: Int, got: Int)
    case emptyAudio
    case weightsNotFound(path: String)
    case weightShapeMismatch(key: String, expected: String, got: String)
    case missingWeight(key: String)

    public var description: String {
        switch self {
        case .invalidAudioChannels(let expected, let got):
            "Expected \(expected) audio channel(s), got \(got)"
        case .invalidSampleRate(let expected, let got):
            "Expected sample rate \(expected) Hz, got \(got) Hz"
        case .emptyAudio:
            "Audio input is empty"
        case .weightsNotFound(let path):
            "Weights file not found: \(path)"
        case .weightShapeMismatch(let key, let expected, let got):
            "Weight shape mismatch for '\(key)': expected \(expected), got \(got)"
        case .missingWeight(let key):
            "Missing required weight: \(key)"
        }
    }
}

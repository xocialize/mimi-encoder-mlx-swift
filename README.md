# mimi-encoder-mlx-swift

Swift / [MLX](https://github.com/ml-explore/mlx-swift) implementation of the **Mimi** neural audio
codec **encoder** (Kyutai) for Apple Silicon — encodes 24 kHz mono audio into discrete RVQ tokens.

Four-stage encode pipeline: SEANet convolutional encoder → causal transformer bottleneck (RoPE) →
stride-2 downsample → split RVQ quantizer. Produces a `[16, T]` codebook-index grid at 12.5 Hz.
Verified 100% codebook match vs the Python reference. Encoder-only (no decoder).

## Usage

```swift
import MimiCodecEncoder

let encoder = MimiEncoder(config: .qwen3TTS12Hz)
try encoder.loadWeights(from: encoderWeightsURL)   // encoder.safetensors
let codes = encoder.encode(audio: audioArray)      // [16, T] at 12.5 Hz, 24 kHz mono input
```

## Weights

Pre-converted MLX weights (`encoder.safetensors`, fp32) are published at
[`mlx-community/mimi-encoder-mlx`](https://huggingface.co/mlx-community/mimi-encoder-mlx),
derived from [`kyutai/mimi`](https://huggingface.co/kyutai/mimi).

## License

- **Port code (this repo):** MIT — see `LICENSE`.
- **Mimi weights:** CC-BY-4.0 (Kyutai) — permissive, attribution required.

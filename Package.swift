// swift-tools-version: 6.0
// Mimi/SEANet Codec Encoder — MLX-Swift implementation for Qwen3-TTS

import PackageDescription

let package = Package(
    name: "MimiCodecEncoder",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(name: "MimiCodecEncoder", targets: ["MimiCodecEncoder"])
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", from: "0.30.0"),
    ],
    targets: [
        .target(
            name: "MimiCodecEncoder",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/MimiCodecEncoder"
        ),
        .testTarget(
            name: "MimiCodecEncoderTests",
            dependencies: ["MimiCodecEncoder"],
            path: "Tests/MimiCodecEncoderTests"
        ),
    ]
)

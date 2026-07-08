// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "NeemaMac",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .executable(name: "neema-mac", targets: ["NeemaMac"]),
        .library(name: "NeemaKit", targets: ["NeemaKit"]),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-protobuf.git", from: "1.28.0"),
        .package(url: "https://github.com/grpc/grpc-swift.git", from: "2.0.0"),
        .package(url: "https://github.com/grpc/grpc-swift-nio-transport.git", from: "1.0.0"),
        .package(url: "https://github.com/grpc/grpc-swift-protobuf.git", from: "1.0.0"),
    ],
    targets: [
        // Library: contract stubs, server, node registry, enrollment + adopt flow.
        .target(
            name: "NeemaKit",
            dependencies: [
                .product(name: "SwiftProtobuf", package: "swift-protobuf"),
                .product(name: "GRPCCore", package: "grpc-swift"),
                .product(name: "GRPCNIOTransportHTTP2", package: "grpc-swift-nio-transport"),
                .product(name: "GRPCProtobuf", package: "grpc-swift-protobuf"),
            ],
            path: "Sources/NeemaKit"
        ),
        // Executable: SwiftUI app shell. Also hosts `--self-test`, a runnable
        // integration check for token validation / revoke / adopt (this machine
        // has only the Command Line Tools, so XCTest/swift-testing aren't
        // available for `swift test`).
        .executableTarget(
            name: "NeemaMac",
            dependencies: ["NeemaKit"],
            path: "Sources/NeemaMac"
        ),
    ]
)

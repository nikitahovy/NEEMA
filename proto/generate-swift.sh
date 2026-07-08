#!/usr/bin/env bash
# Regenerate the Swift gRPC + protobuf stubs from the shared contract.
#
# The Rust side generates at build time via agent/build.rs; the Swift stubs are
# pre-generated and committed under mac/Sources/NeemaMac/Generated so `swift
# build` needs no protoc at build time.
#
# IMPORTANT: the grpc-swift protoc plugin must match the grpc-swift RUNTIME that
# SwiftPM resolves (currently 2.2.x — the latest release). Homebrew's
# protoc-gen-grpc-swift tracks grpc-swift `main` and emits a `MethodDescriptor`
# API that isn't in any released grpc-swift tag yet, so we build the matching
# plugin from the exact grpc-swift-protobuf source SwiftPM already checked out.
# The protobuf message plugin (protoc-gen-swift) is API-stable, so brew's is fine.
#
# Requires: protoc, protoc-gen-swift  (brew install protobuf swift-protobuf)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/mac/Sources/NeemaKit/Generated"
CHECKOUT="$ROOT/mac/.build/checkouts/grpc-swift-protobuf"
mkdir -p "$OUT"

if [ ! -d "$CHECKOUT" ]; then
  echo "Resolving Swift packages first (needed to obtain the matching plugin)..."
  (cd "$ROOT/mac" && swift package resolve)
fi

echo "Building the version-matched protoc-gen-grpc-swift plugin..."
(cd "$CHECKOUT" && swift build --product protoc-gen-grpc-swift)
PLUGIN="$CHECKOUT/.build/debug/protoc-gen-grpc-swift"

echo "Generating stubs..."
protoc \
  --proto_path="$ROOT/proto" \
  --swift_out="$OUT" \
  --swift_opt=Visibility=Public,FileNaming=DropPath \
  --plugin=protoc-gen-grpc-swift="$PLUGIN" \
  --grpc-swift_out="$OUT" \
  --grpc-swift_opt=Visibility=Public,Client=true,Server=true,FileNaming=DropPath \
  "$ROOT/proto/neema.proto"

echo "Generated Swift stubs in $OUT"

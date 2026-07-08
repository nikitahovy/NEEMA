// Generates Rust gRPC stubs from the shared contract at build time using
// tonic 0.14's prost build integration. The generated code lands in OUT_DIR
// and is pulled in via `tonic::include_proto!` in src/proto.rs.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tonic_prost_build::configure()
        .build_client(true)
        .build_server(true)
        .compile_protos(&["../proto/neema.proto"], &["../proto"])?;
    Ok(())
}

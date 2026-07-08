//! Throwaway tonic server for Phase-1 verification.
//!
//! Implements `NeemaControl`, accepts the agent's bidirectional stream, and
//! prints every registration + telemetry message it receives. Not part of the
//! shipped agent — this stands in for the macOS master app (Phase 2) so the
//! telemetry path can be proven end to end on any OS.

#[path = "../proto.rs"]
mod proto;

use std::pin::Pin;

use futures::Stream;
use tonic::transport::Server;
use tonic::{Request, Response, Status, Streaming};

use proto::v1::{
    agent_message,
    neema_control_server::{NeemaControl, NeemaControlServer},
    AgentMessage, RegisterRequest, RegisterResponse, ServerMessage,
};

#[derive(Default)]
struct TestServer;

type ServerStream = Pin<Box<dyn Stream<Item = Result<ServerMessage, Status>> + Send>>;

#[tonic::async_trait]
impl NeemaControl for TestServer {
    type OpenStreamStream = ServerStream;

    async fn open_stream(
        &self,
        request: Request<Streaming<AgentMessage>>,
    ) -> Result<Response<Self::OpenStreamStream>, Status> {
        let peer = request.remote_addr();
        println!("[server] agent connected from {peer:?}");
        let mut inbound = request.into_inner();

        // Read the inbound half inside the response-stream generator so the RPC
        // stays open exactly as long as the agent keeps streaming. We never need
        // to push a ServerMessage back for this test, so the stream yields none.
        let output = async_stream::try_stream! {
            let mut telemetry_count = 0u32;
            while let Some(msg) = futures::StreamExt::next(&mut inbound).await {
                let msg = msg?;
                match msg.payload {
                    Some(agent_message::Payload::Register(reg)) => {
                        if let Some(node) = reg.node {
                            println!(
                                "[server] REGISTER node_id={} hostname={} os={:?} cores={} total_ram={} bytes token={}",
                                node.node_id, node.hostname, node.os, node.cpu_cores,
                                node.total_memory_bytes, reg.join_token
                            );
                        }
                    }
                    Some(agent_message::Payload::Telemetry(t)) => {
                        telemetry_count += 1;
                        println!(
                            "[server] TELEMETRY #{telemetry_count} node={} cpu={:.1}% mem_used={}/{} bytes disk_free={}/{} bytes ts={}",
                            t.node_id, t.cpu_percent, t.used_memory_bytes, t.total_memory_bytes,
                            t.disk_free_bytes, t.disk_total_bytes, t.timestamp_unix_ms
                        );
                    }
                    Some(agent_message::Payload::TaskLog(l)) => {
                        println!("[server] TASK_LOG task={} {} bytes", l.task_id, l.data.len());
                    }
                    Some(agent_message::Payload::TaskStatus(s)) => {
                        println!("[server] TASK_STATUS task={} state={:?}", s.task_id, s.state);
                    }
                    None => {}
                }
                // Keep the generator a Stream of ServerMessage without emitting.
                if false {
                    yield ServerMessage::default();
                }
            }
            println!("[server] agent disconnected");
        };

        Ok(Response::new(Box::pin(output) as Self::OpenStreamStream))
    }

    async fn register(
        &self,
        request: Request<RegisterRequest>,
    ) -> Result<Response<RegisterResponse>, Status> {
        let req = request.into_inner();
        println!("[server] unary REGISTER token={}", req.join_token);
        Ok(Response::new(RegisterResponse {
            accepted: true,
            reason: String::new(),
            assigned_node_id: req.node.map(|n| n.hostname).unwrap_or_default(),
        }))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let addr = std::env::var("NEEMA_BIND")
        .unwrap_or_else(|_| "127.0.0.1:50151".to_string())
        .parse()?;
    println!("[server] NeemaControl listening on {addr}");
    Server::builder()
        .add_service(NeemaControlServer::new(TestServer::default()))
        .serve(addr)
        .await?;
    Ok(())
}

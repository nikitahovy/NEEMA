//! Console agent: collect host metrics and push them to the Mac over the single
//! bidirectional gRPC stream. Shared by the plain `run` subcommand and the
//! Windows service entry point.

use std::time::Duration;

use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

use crate::proto::v1::{
    agent_message, neema_control_client::NeemaControlClient, server_message, AgentMessage,
    RegisterRequest,
};
use crate::telemetry::Collector;

/// How often to push a telemetry sample.
const TELEMETRY_INTERVAL: Duration = Duration::from_secs(2);

/// Everything the agent needs to phone home. Baked into the Windows service's
/// launch arguments at enrollment so it survives reboots.
#[derive(Clone, Debug)]
pub struct AgentConfig {
    pub server: String,
    pub token: String,
    pub node_id: String,
}

impl AgentConfig {
    /// Resolve config from CLI args (`--server`, `--token`, `--node-id`),
    /// falling back to env vars then sensible dev defaults.
    pub fn from_args(args: &[String]) -> Self {
        let get = |flag: &str, env: &str, default: &str| -> String {
            if let Some(i) = args.iter().position(|a| a == flag) {
                if let Some(v) = args.get(i + 1) {
                    return v.clone();
                }
            }
            std::env::var(env).unwrap_or_else(|_| default.to_string())
        };
        AgentConfig {
            server: get("--server", "NEEMA_SERVER", "http://127.0.0.1:50151"),
            token: get("--token", "NEEMA_TOKEN", "dev-token"),
            node_id: get("--node-id", "NEEMA_NODE_ID", "dev-node"),
        }
    }
}

/// Connect, register (presenting the join token), then stream telemetry every
/// 2s until the connection drops. Returns on stream close/error.
pub async fn run(cfg: AgentConfig) -> Result<(), Box<dyn std::error::Error>> {
    eprintln!("[agent] connecting to {}", cfg.server);
    let mut client = NeemaControlClient::connect(cfg.server.clone()).await?;

    let (tx, rx) = mpsc::channel::<AgentMessage>(64);
    let tx_tasks = tx.clone();
    let node_id = cfg.node_id.clone();
    let token = cfg.token.clone();
    tokio::spawn(async move {
        let mut collector = Collector::new();

        let register = AgentMessage {
            payload: Some(agent_message::Payload::Register(RegisterRequest {
                node: Some(collector.node_info(&node_id)),
                join_token: token,
            })),
        };
        if tx.send(register).await.is_err() {
            return;
        }

        tokio::time::sleep(sysinfo::MINIMUM_CPU_UPDATE_INTERVAL).await;

        let mut ticker = tokio::time::interval(TELEMETRY_INTERVAL);
        loop {
            ticker.tick().await;
            let sample = collector.sample(&node_id);
            let msg = AgentMessage {
                payload: Some(agent_message::Payload::Telemetry(sample)),
            };
            if tx.send(msg).await.is_err() {
                break;
            }
        }
    });

    let outbound = ReceiverStream::new(rx);
    let response = client.open_stream(outbound).await?;
    let mut inbound = response.into_inner();

    eprintln!("[agent] stream open; pushing telemetry every {TELEMETRY_INTERVAL:?}");

    while let Some(item) = inbound.next().await {
        match item {
            Ok(server_msg) => match server_msg.payload {
                Some(server_message::Payload::RunTask(task)) => {
                    eprintln!("[agent] RunTask {} -> {}", task.task_id, task.command);
                    let txc = tx_tasks.clone();
                    tokio::spawn(async move { crate::tasks::execute(task, txc).await });
                }
                Some(server_message::Payload::CancelTask(c)) => {
                    eprintln!("[agent] cancel requested for {}", c.task_id);
                }
                Some(server_message::Payload::RegisterResponse(r)) => {
                    eprintln!("[agent] registered: accepted={}", r.accepted);
                }
                None => {}
            },
            Err(status) => {
                eprintln!("[agent] stream error: {status}");
                return Err(status.into());
            }
        }
    }
    Ok(())
}

/// Build a Tokio runtime and run the agent with reconnect/backoff (used by the
/// console path and the Windows service path). Survives the Mac being
/// unreachable or restarting; loops until the process is killed.
pub fn run_blocking(cfg: AgentConfig) -> Result<(), Box<dyn std::error::Error>> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let mut backoff = Duration::from_secs(1);
        let max_backoff = Duration::from_secs(30);
        loop {
            match run(cfg.clone()).await {
                Ok(()) => {
                    eprintln!("[agent] stream closed; reconnecting…");
                    backoff = Duration::from_secs(1); // connected fine; reset
                }
                Err(e) => {
                    eprintln!("[agent] disconnected: {e}; reconnecting in {backoff:?}");
                    backoff = (backoff * 2).min(max_backoff); // exponential backoff
                }
            }
            tokio::time::sleep(backoff).await;
        }
    })
}

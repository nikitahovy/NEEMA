//! Host metric collection via `sysinfo`.
//!
//! Gathers CPU %, total/used RAM, disk free/total, hostname and core count.
//! Static facts (hostname, cores, total RAM) go in `NodeInfo` at registration;
//! the live gauges (CPU/RAM/disk) go in each `Telemetry` sample.

use std::time::{SystemTime, UNIX_EPOCH};

use sysinfo::{Disks, System};

use crate::proto::v1::{NodeInfo, Telemetry};

/// Owns the `sysinfo` handles so successive samples can compute CPU deltas.
pub struct Collector {
    sys: System,
    disks: Disks,
}

impl Collector {
    /// Create and prime the collector. CPU usage needs two refreshes separated
    /// by at least `MINIMUM_CPU_UPDATE_INTERVAL`, so we take a baseline here.
    pub fn new() -> Self {
        let mut sys = System::new_all();
        sys.refresh_cpu_usage();
        let disks = Disks::new_with_refreshed_list();
        Self { sys, disks }
    }

    /// Static node description for the registration handshake.
    pub fn node_info(&self, node_id: &str) -> NodeInfo {
        NodeInfo {
            node_id: node_id.to_string(),
            hostname: System::host_name().unwrap_or_else(|| "unknown".into()),
            os: format!(
                "{} {}",
                System::name().unwrap_or_else(|| std::env::consts::OS.into()),
                System::os_version().unwrap_or_default()
            )
            .trim()
            .to_string(),
            cpu_cores: self.sys.cpus().len() as u32,
            total_memory_bytes: self.sys.total_memory(),
            agent_version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }

    /// Take one live telemetry sample. Refreshes CPU, memory and disks.
    pub fn sample(&mut self, node_id: &str) -> Telemetry {
        self.sys.refresh_cpu_usage();
        self.sys.refresh_memory();
        self.disks.refresh(true);

        let (disk_free, disk_total) = primary_disk(&self.disks);

        Telemetry {
            node_id: node_id.to_string(),
            cpu_percent: self.sys.global_cpu_usage() as f64,
            total_memory_bytes: self.sys.total_memory(),
            used_memory_bytes: self.sys.used_memory(),
            disk_free_bytes: disk_free,
            disk_total_bytes: disk_total,
            timestamp_unix_ms: now_unix_ms(),
        }
    }
}

/// Pick the primary volume: the one mounted at "/" if present, else the disk
/// with the largest total capacity. Returns (available_bytes, total_bytes).
fn primary_disk(disks: &Disks) -> (u64, u64) {
    let root = disks
        .list()
        .iter()
        .find(|d| d.mount_point() == std::path::Path::new("/"));
    let chosen = root.or_else(|| disks.list().iter().max_by_key(|d| d.total_space()));
    match chosen {
        Some(d) => (d.available_space(), d.total_space()),
        None => (0, 0),
    }
}

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

//! NEEMA agent entry point.
//!
//! Subcommands:
//!   run                console agent (default) — connect + stream telemetry
//!   install            (Windows) register as an auto-start service + start it
//!   uninstall          (Windows) stop + delete the service
//!   service            (Windows) SCM entry point (invoked by the service manager)
//!
//! Flags (any subcommand): --server <url> --token <join-token> --node-id <id>.

mod agent;
mod proto;
mod tasks;
mod telemetry;

#[cfg(windows)]
mod service;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("run");

    match cmd {
        "install" => cmd_install(&args),
        "uninstall" => cmd_uninstall(),
        "service" => cmd_service(),
        // "run" or bare flags -> console agent.
        _ => {
            let cfg = agent::AgentConfig::from_args(&args);
            if let Err(e) = agent::run_blocking(cfg) {
                eprintln!("[agent] fatal: {e}");
                std::process::exit(1);
            }
        }
    }
}

fn cmd_install(args: &[String]) {
    #[cfg(windows)]
    {
        let cfg = agent::AgentConfig::from_args(args);
        match service::install(&cfg.server, &cfg.token) {
            Ok(()) => println!(
                "[agent] NeemaAgent service installed (server={}, auto-start, restart-on-failure) and started",
                cfg.server
            ),
            Err(e) => {
                eprintln!("[agent] install failed: {e}");
                std::process::exit(1);
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = args;
        eprintln!("[agent] 'install' is only supported on Windows");
        std::process::exit(2);
    }
}

fn cmd_uninstall() {
    #[cfg(windows)]
    {
        match service::uninstall() {
            Ok(()) => println!("[agent] NeemaAgent service uninstalled"),
            Err(e) => {
                eprintln!("[agent] uninstall failed: {e}");
                std::process::exit(1);
            }
        }
    }
    #[cfg(not(windows))]
    {
        eprintln!("[agent] 'uninstall' is only supported on Windows");
        std::process::exit(2);
    }
}

fn cmd_service() {
    #[cfg(windows)]
    {
        if let Err(e) = service::run() {
            eprintln!("[agent] service dispatcher failed: {e}");
            std::process::exit(1);
        }
    }
    #[cfg(not(windows))]
    {
        eprintln!("[agent] 'service' is only supported on Windows");
        std::process::exit(2);
    }
}

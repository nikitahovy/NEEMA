//! Windows Service integration (real, via the `windows-service` crate).
//!
//! `install` registers the agent as an auto-start service with restart-on-failure
//! and bakes the Mac address + join token into its launch arguments, so the node
//! reconnects on every boot. `run` is the SCM entry point. This whole module is
//! compiled only on Windows.

use std::ffi::OsString;
use std::time::Duration;

use windows_service::service::{
    ServiceAccess, ServiceAction, ServiceActionType, ServiceControl, ServiceControlAccept,
    ServiceErrorControl, ServiceExitCode, ServiceFailureActions, ServiceFailureResetPeriod,
    ServiceInfo, ServiceStartType, ServiceState, ServiceStatus, ServiceType,
};
use windows_service::service_control_handler::{self, ServiceControlHandlerResult};
use windows_service::service_manager::{ServiceManager, ServiceManagerAccess};
use windows_service::{define_windows_service, service_dispatcher};

/// Service key name (as seen by `sc.exe` / the SCM).
const SERVICE_NAME: &str = "NeemaAgent";
const SERVICE_DISPLAY_NAME: &str = "NEEMA Agent";
const SERVICE_TYPE: ServiceType = ServiceType::OWN_PROCESS;

/// Install the service: auto-start, restart-on-failure, Mac address + token baked
/// into the launch arguments. Then start it.
pub fn install(server: &str, token: &str) -> windows_service::Result<()> {
    let manager_access = ServiceManagerAccess::CONNECT | ServiceManagerAccess::CREATE_SERVICE;
    let manager = ServiceManager::local_computer(None::<&str>, manager_access)?;

    let exe_path = std::env::current_exe().expect("current exe path");
    let launch_arguments = vec![
        OsString::from("service"),
        OsString::from("--server"),
        OsString::from(server),
        OsString::from("--token"),
        OsString::from(token),
    ];

    let service_info = ServiceInfo {
        name: OsString::from(SERVICE_NAME),
        display_name: OsString::from(SERVICE_DISPLAY_NAME),
        service_type: SERVICE_TYPE,
        start_type: ServiceStartType::AutoStart, // survive reboots
        error_control: ServiceErrorControl::Normal,
        executable_path: exe_path,
        launch_arguments,
        dependencies: vec![],
        account_name: None, // LocalSystem
        account_password: None,
    };

    let service = manager.create_service(
        &service_info,
        ServiceAccess::CHANGE_CONFIG | ServiceAccess::START,
    )?;
    service.set_description("NEEMA compute-node agent — streams telemetry and runs tasks.")?;

    // Restart-on-failure: restart after 5s, 10s, then 30s; reset the counter daily.
    let failure_actions = ServiceFailureActions {
        reset_period: ServiceFailureResetPeriod::After(Duration::from_secs(86_400)),
        reboot_msg: None,
        command: None,
        actions: Some(vec![
            ServiceAction {
                action_type: ServiceActionType::Restart,
                delay: Duration::from_secs(5),
            },
            ServiceAction {
                action_type: ServiceActionType::Restart,
                delay: Duration::from_secs(10),
            },
            ServiceAction {
                action_type: ServiceActionType::Restart,
                delay: Duration::from_secs(30),
            },
        ]),
    };
    service.update_failure_actions(failure_actions)?;
    service.set_failure_actions_on_non_crash_failures(true)?;

    let no_args: [OsString; 0] = [];
    service.start(&no_args)?;
    Ok(())
}

/// Stop (if running) and delete the service.
pub fn uninstall() -> windows_service::Result<()> {
    let manager = ServiceManager::local_computer(None::<&str>, ServiceManagerAccess::CONNECT)?;
    let access = ServiceAccess::QUERY_STATUS | ServiceAccess::STOP | ServiceAccess::DELETE;
    let service = manager.open_service(SERVICE_NAME, access)?;

    if service.query_status()?.current_state != ServiceState::Stopped {
        service.stop()?;
    }
    service.delete()?;
    Ok(())
}

define_windows_service!(ffi_service_main, service_main);

fn service_main(_arguments: Vec<OsString>) {
    // Config comes from the baked-in ImagePath arguments (std::env::args), not the
    // per-start arguments, so it's the same on every reboot.
    if let Err(e) = run_service() {
        eprintln!("[service] fatal: {e}");
    }
}

fn run_service() -> windows_service::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cfg = crate::agent::AgentConfig::from_args(&args);

    let (shutdown_tx, shutdown_rx) = std::sync::mpsc::channel::<()>();

    let event_handler = move |control_event| -> ServiceControlHandlerResult {
        match control_event {
            ServiceControl::Interrogate => ServiceControlHandlerResult::NoError,
            ServiceControl::Stop => {
                let _ = shutdown_tx.send(());
                ServiceControlHandlerResult::NoError
            }
            _ => ServiceControlHandlerResult::NotImplemented,
        }
    };

    let status_handle = service_control_handler::register(SERVICE_NAME, event_handler)?;

    status_handle.set_service_status(ServiceStatus {
        service_type: SERVICE_TYPE,
        current_state: ServiceState::Running,
        controls_accepted: ServiceControlAccept::STOP,
        exit_code: ServiceExitCode::Win32(0),
        checkpoint: 0,
        wait_hint: Duration::default(),
        process_id: None,
    })?;

    // Run the agent with a reconnect loop on a background thread so it survives
    // the Mac being temporarily unreachable.
    let agent_cfg = cfg.clone();
    let worker = std::thread::spawn(move || {
        let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
        rt.block_on(async move {
            loop {
                if let Err(e) = crate::agent::run(agent_cfg.clone()).await {
                    eprintln!("[service] agent disconnected: {e}");
                }
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        });
    });

    // Block until the SCM asks us to stop.
    let _ = shutdown_rx.recv();

    status_handle.set_service_status(ServiceStatus {
        service_type: SERVICE_TYPE,
        current_state: ServiceState::Stopped,
        controls_accepted: ServiceControlAccept::empty(),
        exit_code: ServiceExitCode::Win32(0),
        checkpoint: 0,
        wait_hint: Duration::default(),
        process_id: None,
    })?;

    drop(worker); // detached; process teardown stops it
    Ok(())
}

/// SCM entry point: hand control to the service dispatcher.
pub fn run() -> windows_service::Result<()> {
    service_dispatcher::start(SERVICE_NAME, ffi_service_main)
}

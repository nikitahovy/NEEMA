//! Task execution: launch a command, stream its stdout/stderr back as `TaskLog`
//! messages, and report the exit code via `TaskStatus`. On Windows the process is
//! confined to a Job Object with the requested memory + CPU limits (real
//! `windows` crate calls, see the `jobobject` submodule). On other platforms the
//! process runs unconfined (dev only); the streaming + status path is identical.

use std::process::Stdio;

use tokio::io::AsyncReadExt;
use tokio::sync::mpsc;

use crate::proto::v1::{
    agent_message, task_log, task_status, AgentMessage, RunTask, TaskLog, TaskStatus,
};

fn now_ms() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn status(task_id: &str, state: task_status::State, exit_code: i32, message: &str) -> AgentMessage {
    AgentMessage {
        payload: Some(agent_message::Payload::TaskStatus(TaskStatus {
            task_id: task_id.to_string(),
            state: state as i32,
            exit_code,
            message: message.to_string(),
        })),
    }
}

fn log(task_id: &str, stream: task_log::Stream, data: Vec<u8>) -> AgentMessage {
    AgentMessage {
        payload: Some(agent_message::Payload::TaskLog(TaskLog {
            task_id: task_id.to_string(),
            stream: stream as i32,
            data,
            timestamp_unix_ms: now_ms(),
        })),
    }
}

/// Run a task to completion, emitting TaskStatus (RUNNING → EXITED/FAILED) and
/// TaskLog messages onto the outbound stream.
pub async fn execute(task: RunTask, tx: mpsc::Sender<AgentMessage>) {
    let task_id = task.task_id.clone();
    let _ = tx.send(status(&task_id, task_status::State::Running, 0, "started")).await;

    let mut command = tokio::process::Command::new(&task.command);
    command.args(&task.args);
    if !task.working_dir.is_empty() {
        command.current_dir(&task.working_dir);
    }
    for (k, v) in &task.env {
        command.env(k, v);
    }
    command.stdin(Stdio::null());
    command.stdout(Stdio::piped());
    command.stderr(Stdio::piped());

    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(e) => {
            let _ = tx
                .send(status(&task_id, task_status::State::Failed, -1, &format!("spawn failed: {e}")))
                .await;
            return;
        }
    };

    // On Windows, confine the freshly-spawned process to a Job Object carrying the
    // memory + CPU caps. The handle is kept alive until the process exits.
    #[cfg(windows)]
    let _job = match child.raw_handle() {
        Some(handle) => match jobobject::confine(handle, task.limits.as_ref()) {
            Ok(job) => Some(job),
            Err(e) => {
                eprintln!("[task {task_id}] job object setup failed: {e}");
                None
            }
        },
        None => None,
    };

    // Pump stdout/stderr concurrently into TaskLog messages.
    let mut pumps = Vec::new();
    if let Some(out) = child.stdout.take() {
        pumps.push(tokio::spawn(pump(out, task_id.clone(), task_log::Stream::Stdout, tx.clone())));
    }
    if let Some(err) = child.stderr.take() {
        pumps.push(tokio::spawn(pump(err, task_id.clone(), task_log::Stream::Stderr, tx.clone())));
    }

    let wait_result = child.wait().await;
    for p in pumps {
        let _ = p.await;
    }

    match wait_result {
        Ok(exit) => {
            let code = exit.code().unwrap_or(-1);
            let msg = if exit.success() { "exited" } else { "exited non-zero" };
            let _ = tx.send(status(&task_id, task_status::State::Exited, code, msg)).await;
        }
        Err(e) => {
            let _ = tx
                .send(status(&task_id, task_status::State::Failed, -1, &format!("wait failed: {e}")))
                .await;
        }
    }

    #[cfg(windows)]
    drop(_job); // closing the job (KILL_ON_JOB_CLOSE) reaps any stragglers
}

async fn pump<R>(mut reader: R, task_id: String, stream: task_log::Stream, tx: mpsc::Sender<AgentMessage>)
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut buf = [0u8; 4096];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                if tx.send(log(&task_id, stream, buf[..n].to_vec())).await.is_err() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

/// Real Windows Job Object enforcement. Only compiled on Windows.
#[cfg(windows)]
mod jobobject {
    use std::ffi::c_void;
    use std::os::windows::io::RawHandle;

    use crate::proto::v1::ResourceLimits;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, SetInformationJobObject,
        JobObjectCpuRateControlInformation, JobObjectExtendedLimitInformation,
        JOBOBJECT_CPU_RATE_CONTROL_INFORMATION, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_CPU_RATE_CONTROL_ENABLE, JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP,
        JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// RAII wrapper: closing the job object kills any process still assigned to it
    /// (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE).
    pub struct Job(HANDLE);

    // A job-object kernel handle is safe to move/hold across threads (the task
    // executor keeps it alive across `.await` on a multi-threaded runtime).
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    impl Drop for Job {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    /// Create a Job Object with the requested memory + CPU caps and assign the
    /// given process handle to it.
    pub fn confine(process: RawHandle, limits: Option<&ResourceLimits>) -> windows::core::Result<Job> {
        unsafe {
            let job = CreateJobObjectW(None, None)?;

            // Memory cap via JOBOBJECT_EXTENDED_LIMIT_INFORMATION.
            if let Some(mem) = limits.map(|l| l.memory_limit_bytes).filter(|&b| b > 0) {
                let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
                info.BasicLimitInformation.LimitFlags =
                    JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                info.JobMemoryLimit = mem as usize;
                SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const c_void,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )?;
            }

            // CPU cap via JOBOBJECT_CPU_RATE_CONTROL_INFORMATION (hard cap).
            if let Some(cpu) = limits.map(|l| l.cpu_percent).filter(|&p| p > 0 && p < 100) {
                let mut info = JOBOBJECT_CPU_RATE_CONTROL_INFORMATION::default();
                info.ControlFlags =
                    JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP;
                // CpuRate is expressed in 1/100ths of a percent (50% => 5000).
                info.Anonymous.CpuRate = cpu * 100;
                SetInformationJobObject(
                    job,
                    JobObjectCpuRateControlInformation,
                    &info as *const _ as *const c_void,
                    std::mem::size_of::<JOBOBJECT_CPU_RATE_CONTROL_INFORMATION>() as u32,
                )?;
            }

            AssignProcessToJobObject(job, HANDLE(process as *mut c_void))?;
            Ok(Job(job))
        }
    }
}

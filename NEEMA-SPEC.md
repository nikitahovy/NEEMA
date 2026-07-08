# NEEMA — Build Spec & `/goal` Timeline

This file is **background context** for Claude Code. It is NOT the goal itself.
Keep this in the repo root (or reference it from `CLAUDE.md`). You drive the build
with the `/goal` conditions in the "Timeline" section — each one is short and
mechanically checkable, and points back at the phase defined here.

---

## What NEEMA is

A control plane that lets a macOS master app adopt and control my own Windows PCs as
compute nodes. Standard homelab orchestration on hardware I own (think
Portainer / Nomad / Coolify): a Mac dashboard, a lightweight agent on each Windows PC,
live telemetry, SSH-based enrollment, and manual job placement with resource limits.

## Locked stack (do not substitute)

- **Master app:** SwiftUI (macOS), also hosts the gRPC **server**.
- **Agent:** Rust, runs as a **Windows Service**, is the gRPC **client** (dials home).
- **Transport:** gRPC — `tonic` (Rust) + `grpc-swift` (Swift). One bidirectional stream
  per node: telemetry + logs flow agent→Mac, commands flow Mac→agent.
- **Scheduling:** manual placement only ("run this command on node X"). Design the data
  model so auto-placement and DAG dependencies can drop in later.
- **Resource limits on Windows:** Windows **Job Objects** via the `windows` crate
  (`CreateJobObject`, `AssignProcessToJobObject`, `SetInformationJobObject` with
  `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` for memory +
  `JOBOBJECT_CPU_RATE_CONTROL_INFORMATION` for CPU). NO Docker, no cgroups, no WSL.
- **Enrollment:** Mac SSHes into the PC (Windows OpenSSH Server), runs a PowerShell
  bootstrap that drops the agent binary, installs it as a Windows Service (via the
  `windows-service` crate), bakes in the Mac's address + a join token, and starts it.

## Architecture notes

- Mac needs a stable LAN address; bake it into the join token so agents know where home is.
- Agent must reconnect with exponential backoff and survive reboots (auto-start service).
- Join token gates enrollment so stray devices can't register. Support revoking a node.
- Keep a shared `.proto` file as the single source of truth for both sides.

---

## Phases (each has a TEST — the TEST becomes a `/goal` condition)

### Phase 0 — Scaffold + contract
- Monorepo: `/agent` (Rust), `/mac` (SwiftUI), `/proto` (shared `.proto`).
- Define `neema.proto`: Node registration, Telemetry stream, RunTask command, TaskLog
  stream, TaskStatus. Generate Rust (`tonic-build`) and Swift (`grpc-swift`) stubs.
- **TEST:** both sides compile against the generated stubs.

### Phase 1 — Agent telemetry
- Rust agent collects CPU %, total/used RAM, disk free, hostname, core count (`sysinfo`).
- Connects to a gRPC server address, opens the bidirectional stream, pushes telemetry every 2s.
- **TEST:** run agent against a throwaway `tonic` server; telemetry prints server-side.
  (Dev on any OS is fine here; Windows Service packaging comes in Phase 3.)

### Phase 2 — SwiftUI dashboard + gRPC server
- SwiftUI app hosts the `grpc-swift` server (managed alongside app lifecycle via NIO).
- Dashboard lists connected nodes; each shows live CPU/RAM/disk bars from the stream.
- Node "waking up" appears on connect; flatlines/greys out on disconnect (last-seen heartbeat).
- **TEST:** start Mac app, run the Phase-1 agent pointed at it; node appears and metrics update live.

### Phase 3 — SSH-adopt enrollment (Windows) — *hardware in the loop*
- Mac UI: "Adopt device" → enter PC IP + admin creds. Mac SSHes in over Windows OpenSSH.
- PowerShell bootstrap: copy agent `.exe`, install as Windows Service (auto-start, restart
  on failure), pass Mac address + join token, start service.
- Agent validates the join token on connect; server rejects bad tokens. Support "revoke node".
- Cross-compiling the agent for Windows from macOS is fiddly. If blocked, generate a GitHub
  Actions workflow that builds the Windows agent `.exe`.
- **TEST:** from a clean Windows PC, click Adopt; the node self-installs, starts on boot,
  and appears in the dashboard with valid telemetry.

### Phase 4 — Manual job execution with resource limits — *hardware in the loop*
- Mac UI: pick a node, enter a command, set memory cap (GB) + CPU cap (%). Send RunTask.
- Agent launches the process INSIDE a Windows Job Object with those limits; streams
  stdout/stderr back over TaskLog; reports exit code via TaskStatus.
- Mac shows live logs and final status per task.
- Ship a demo job (PowerShell script that burns CPU / allocates memory so limits are
  visibly enforced). I'll later swap in a real backtest.
- **TEST:** run the demo job capped at e.g. 1GB / 50%; logs stream live, the cap is
  actually enforced (process can't exceed the memory limit), exit code reported.

### Phase 5 — Allocation UI + persistence + polish
- Each node rendered as a resource bar with allocated slices carved out per running task.
- Persist known nodes + tokens across app restarts. Reconnect handling end to end.
- Loud, satisfying adoption moment in the UI (node pulses in, resources populate).
- **TEST:** restart Mac app → known nodes reappear and reconnect; a running task's
  allocation is visible as a carved slice on the node's bar.

## Deliverables
- Working monorepo, README with setup for Mac app + building/installing the Windows agent,
  the shared `.proto`, and the demo job. Each phase's test documented so I can re-run it.

---

## Timeline — the `/goal` command sequence

Run these **one at a time, in order.** Turn on **auto mode** first so it doesn't stop for
per-tool approval between turns. Each condition restates a measurable finish line and a
turn cap so a goal can't spin forever.

> Autonomous (Claude Code can prove "done" by itself): Phases 0, 1, and the buildable
> parts of 2 and 5.
> Hardware-in-the-loop (needs your physical Windows PC to verify): Phases 3 and 4 — run
> these interactively, not as an unattended `/goal`, because the proof lives on your PC,
> not in Claude Code's transcript.

**Phase 0**
```
/goal Following NEEMA-SPEC.md Phase 0: the monorepo (/agent Rust, /mac SwiftUI, /proto)
exists, neema.proto defines Node registration + Telemetry + RunTask + TaskLog + TaskStatus,
and BOTH sides generate stubs and compile cleanly. Prove it: `cargo build` in /agent exits 0
AND `swift build` in /mac exits 0, with both outputs shown in the transcript. Do not stub out
the proto types. Stop after 25 turns if not met.
```

**Phase 1**
```
/goal Following NEEMA-SPEC.md Phase 1: the Rust agent collects CPU/RAM/disk/hostname/cores
via sysinfo and pushes telemetry every 2s over the gRPC bidirectional stream. Prove it: start
a throwaway tonic server and the agent, and show at least 3 telemetry messages received
server-side in the transcript with real non-zero metric values. Stop after 30 turns if not met.
```

**Phase 2**
```
/goal Following NEEMA-SPEC.md Phase 2: the SwiftUI app hosts the grpc-swift server and the
dashboard renders connected nodes with live CPU/RAM/disk bars, plus connect/disconnect
(last-seen) handling. Prove it: `swift build` exits 0, and a headless/unit test or logged
server callback shows telemetry from the Phase-1 agent arriving and updating node state. Stop
after 30 turns if not met. (Visual confirmation of the live UI I will do by hand.)
```

**Phase 3 — run interactively, not as an unattended goal**
Build it with a normal prompt ("implement NEEMA-SPEC.md Phase 3"), then physically adopt a
Windows PC yourself. If you still want a goal for the *buildable* half:
```
/goal Following NEEMA-SPEC.md Phase 3: implement the SSH-adopt flow (Mac SSHes into a
Windows host, PowerShell bootstrap installs the Rust agent as a Windows Service with
auto-start + restart-on-failure, bakes in Mac address + join token), token validation on
connect with server-side rejection of bad tokens, and a revoke-node path. Since I have no
Windows PC in this loop, prove it by: agent cross-build for Windows succeeds (or a GitHub
Actions workflow that builds the .exe is committed) AND a unit test shows bad-token rejection
and good-token acceptance. Stop after 35 turns if not met.
```

**Phase 4 — run interactively, not as an unattended goal**
Same reason — the Job Object limits can only be truly verified on Windows. Build with a normal
prompt, then run the demo job on your PC and watch the cap hold.

**Phase 5**
```
/goal Following NEEMA-SPEC.md Phase 5: nodes render as resource bars with per-task allocated
slices, known nodes + tokens persist across restarts, and reconnect handling works end to end.
Prove it: `swift build` exits 0 AND a test shows persisted nodes reload and a running task's
allocation is represented as a carved slice in the node's state model. Stop after 30 turns
if not met.
```

## Operating notes
- `/goal` needs Claude Code **v2.1.139+**. One goal per session; `/goal` with no argument
  shows turns/tokens spent; `/goal clear` stops it.
- The evaluator only sees the transcript — so every condition above asks Claude to *show* the
  proof (a build exit, printed telemetry, a passing test) rather than just assert "done."
- Don't leave an open-ended goal running overnight; each condition here has a turn cap, and
  be ready to Ctrl+C.
- If a phase stalls, `/goal clear`, fix the blocker interactively, then re-issue that one
  phase's goal rather than restarting the whole build.

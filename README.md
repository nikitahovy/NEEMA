# NEEMA

A control plane for adopting and controlling my own Windows PCs as compute nodes
from a macOS master app. Homelab-style orchestration on owned hardware: a Mac
dashboard, a lightweight Rust agent per Windows PC, live telemetry, SSH-based
enrollment, and manual job placement with resource limits.

See [`NEEMA-SPEC.md`](./NEEMA-SPEC.md) for the full spec and phased plan.

## Layout

```
proto/            Shared gRPC contract — single source of truth for both sides.
  neema.proto       Node registration, Telemetry, RunTask, TaskLog, TaskStatus.
  generate-swift.sh Regenerates the committed Swift stubs from neema.proto.
agent/            Rust agent (gRPC client), runs on each Windows compute node.
mac/              SwiftUI macOS master app (hosts the gRPC server).
```

- **Master app:** SwiftUI (macOS) + `grpc-swift` v2 server.
- **Agent:** Rust + `tonic` client (later packaged as a Windows Service).
- **Transport:** one bidirectional stream per node (`OpenStream`) — telemetry &
  logs flow agent→Mac, commands flow Mac→agent — plus a unary `Register` RPC.

## Prerequisites

```bash
# Rust (agent) — stubs are generated at build time by agent/build.rs.
rustup default stable
brew install protobuf            # protoc, used by tonic-prost-build

# Swift (mac) — stubs are pre-generated and committed under mac/Sources.
brew install swift-protobuf protoc-gen-grpc-swift   # only needed to regenerate
```

## Build (Phase 0 test — both sides compile against the generated stubs)

```bash
cd agent && cargo build      # exits 0
cd ../mac && swift build     # exits 0
```

## Codegen

- **Rust:** `agent/build.rs` runs `tonic-prost-build` on `../proto/neema.proto`
  at every `cargo build`. Nothing is committed.
- **Swift:** stubs are committed under `mac/Sources/NeemaMac/Generated/`. To
  regenerate after editing the proto:

  ```bash
  ./proto/generate-swift.sh
  ```

`proto/neema.proto` is the single source of truth; both generators read it.

## Enrollment, tokens & revoke (Phase 3)

- **Adopt a device:** in the app, click **Adopt device**, enter the Windows
  host IP + admin user (+ optional SSH key) and the local `neema-agent.exe`. The
  Mac `scp`s the binary over and `ssh`es in to run a PowerShell bootstrap that
  installs the agent as an **auto-start, restart-on-failure Windows Service**
  (real `windows-service` crate calls in the agent's `install` command), baking
  in the Mac address + join token.
- **Join tokens:** the server authorizes every join (both `Register` and the
  `OpenStream` handshake) through `Enrollment`. A bad/missing token or a revoked
  node is rejected; `OpenStream` closes with `unauthenticated`.
- **Revoke:** the ✕ on a node card drops it and refuses its future reconnects.

### Windows agent binary

Cross-compiling MSVC from macOS is fiddly, so `neema-agent.exe` is built in CI:
`.github/workflows/windows-agent.yml` builds it on `windows-latest`
(`x86_64-pc-windows-msvc`) and uploads it as an artifact. The Windows service
code is `#[cfg(windows)]`-gated; validate it locally without a linker via
`cargo check --target x86_64-pc-windows-gnu` in `agent/`.

### Phase-3 test (no Windows box needed)

```bash
cd mac && swift build && ./.build/debug/neema-mac --self-test
```

Prints ACCEPTED/REJECTED for good/bad/missing tokens, the revoke path, and the
adopt bootstrap; exits non-zero on any failure. (This machine has only the
Command Line Tools, so `swift test`'s XCTest/swift-testing aren't available —
the self-test is the runnable integration check.)

## Tasks, limits, allocation & persistence (Phases 4–5)

- **Run a task:** the ▶ on a node card opens a sheet — command, args, memory cap
  (GB), CPU cap (%). It rides the existing `OpenStream` envelope to the agent as
  a `RunTask`. The agent streams stdout/stderr back as `TaskLog` and reports the
  exit code via `TaskStatus`; the card shows live logs + final status per task.
- **Resource limits (Windows):** the agent launches the process inside a **Job
  Object** — `CreateJobObjectW`, `SetInformationJobObject` with
  `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` (memory) +
  `JOBOBJECT_CPU_RATE_CONTROL_INFORMATION` (hard CPU cap),
  `AssignProcessToJobObject` — via the `windows` crate (`agent/src/tasks.rs`,
  `#[cfg(windows)]`). On macOS the process runs unconfined for dev; the
  streaming + status path is identical.
- **Demo job:** `jobs/demo-burn.ps1` burns CPU and allocates memory so a cap is
  visibly enforced on real hardware.
- **Allocation UI:** each node renders a carved allocation bar with a slice per
  running task (`allocations(forNode:)`).
- **Persistence:** known nodes + join/per-node tokens + revoked ids are written
  to `~/Library/Application Support/NEEMA/state.json` and reloaded on launch
  (reloaded nodes start offline and flip online when their agent redials).

### Phase 4/5 test (no Windows box needed)

```bash
cd mac && swift build && ./.build/debug/neema-mac --self-test   # asserts routing, status, allocation, persistence, reconnect
# Real end-to-end RunTask over gRPC (agent runs a process on macOS):
./.build/debug/neema-mac --headless --demo-task &   # then, in agent/: cargo run
```

Validate the real Windows Job Object code compiles without a linker:
`cargo check --target x86_64-pc-windows-gnu` in `agent/`.

## Phases

Phases 0–2 (scaffold + contract, agent telemetry, dashboard + server) and the
buildable halves of Phases 3–5 (SSH adopt, token validation, revoke, Windows
service + Job Object code, RunTask/TaskLog/TaskStatus, allocation UI,
persistence, reconnect) are complete and proven on macOS. The hardware-in-the-
loop steps — physically adopting a Windows PC and watching a memory/CPU cap
hold — are the remaining manual verification, per `NEEMA-SPEC.md`.

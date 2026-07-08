import Foundation

/// Runnable integration checks for the Phase-3 authorization + adopt logic.
/// This toolchain has only the Command Line Tools (no XCTest / swift-testing),
/// so instead of `swift test` we expose a deterministic self-test that exercises
/// the real code paths and prints ACCEPTED / REJECTED evidence. Invoked via
/// `neema-mac --self-test`; returns true iff every check passes.
@MainActor
public func runSelfTests() -> Bool {
    var failures = 0
    func check(_ name: String, _ condition: Bool) {
        print("  [\(condition ? "PASS" : "FAIL")] \(name)")
        if !condition { failures += 1 }
    }

    let joinToken = "s3cret-join-token"
    let enrollment = Enrollment(joinToken: joinToken)

    print("== Token validation (the decision both Register and OpenStream use) ==")

    // Good token -> ACCEPTED
    let good = enrollment.authorize(presentedToken: joinToken,
                                    requestedNodeID: "node-a", hostname: "win-a", revoked: [])
    print("  good token -> \(describe(good))")
    check("good token ACCEPTED", good == .accepted(nodeID: "node-a"))

    // Bad token -> REJECTED
    let bad = enrollment.authorize(presentedToken: "wrong-token",
                                   requestedNodeID: "node-a", hostname: "win-a", revoked: [])
    print("  bad token  -> \(describe(bad))")
    check("bad token REJECTED", bad == .rejected(reason: "invalid join token"))

    // Missing token -> REJECTED
    let missing = enrollment.authorize(presentedToken: "",
                                       requestedNodeID: "node-a", hostname: "win-a", revoked: [])
    print("  no token   -> \(describe(missing))")
    check("missing token REJECTED", missing == .rejected(reason: "missing join token"))

    print("== Revoke-node path ==")
    let registry = NodeRegistry(staleAfter: 5)
    registry.logger = { _ in }
    registry.register(nodeID: "node-a", hostname: "win-a", os: "Windows",
                      cpuCores: 8, totalMemoryBytes: 16_000_000_000)
    let presentBefore = registry.nodes["node-a"] != nil
    registry.revoke(nodeID: "node-a")
    let droppedAfter = registry.nodes["node-a"] == nil
    check("revoke drops the node", presentBefore && droppedAfter)

    // Good token, but the node is revoked -> REJECTED (refuses reconnect)
    let revokedAttempt = enrollment.authorize(presentedToken: joinToken,
                                              requestedNodeID: "node-a", hostname: "win-a",
                                              revoked: registry.revokedSnapshot())
    print("  revoked node reconnect (good token) -> \(describe(revokedAttempt))")
    check("revoked node REJECTED on reconnect", revokedAttempt == .rejected(reason: "node revoked"))

    print("== Adopt device (SSH bootstrap) ==")
    let target = AdoptDevice.Target(host: "192.168.1.42", username: "Administrator",
                                    identityFile: "/Users/me/.ssh/id_ed25519")
    let plan = AdoptDevice.Plan(macAddress: "http://192.168.1.10:50151",
                                joinToken: joinToken, localAgentExe: "/tmp/neema-agent.exe")
    let script = AdoptDevice.bootstrapScript(plan: plan)
    check("bootstrap installs service with Mac address",
          script.contains("install --server 'http://192.168.1.10:50151'"))
    check("bootstrap bakes in join token", script.contains("--token 's3cret-join-token'"))
    check("bootstrap references installed exe", script.contains(#"C:\Program Files\NEEMA\neema-agent.exe"#))

    let commands = AdoptDevice().plannedCommands(target: target, plan: plan)
    check("planned commands are scp then ssh", commands.map(\.tool) == ["scp", "ssh"])
    if let ssh = commands.last, let i = ssh.arguments.firstIndex(of: "-EncodedCommand"),
       i + 1 < ssh.arguments.count,
       let data = Data(base64Encoded: ssh.arguments[i + 1]),
       let decoded = String(data: data, encoding: .utf16LittleEndian) {
        check("ssh -EncodedCommand decodes back to bootstrap", decoded == script)
    } else {
        check("ssh -EncodedCommand decodes back to bootstrap", false)
    }

    // adopt() drives the commands; success on exit 0, throws on failure.
    let ran = ToolLog()
    let ok = AdoptDevice(runner: { cmd in ran.add(cmd.tool)
        return AdoptDevice.CommandResult(exitCode: 0, stdout: "ok") })
    do { try ok.adopt(target: target, plan: plan); check("adopt runs scp+ssh on success", ran.value == ["scp", "ssh"]) }
    catch { check("adopt runs scp+ssh on success", false) }

    let failing = AdoptDevice(runner: { _ in AdoptDevice.CommandResult(exitCode: 255, stderr: "denied") })
    var threw = false
    do { try failing.adopt(target: target, plan: plan) } catch { threw = true }
    check("adopt throws on command failure", threw)

    print("== RunTask routing + status (Phase 4) ==")
    let bus = CommandBus()
    let reg = NodeRegistry(staleAfter: 5, joinToken: joinToken)
    reg.logger = { _ in }
    reg.register(nodeID: "node-a", hostname: "win-a", os: "Windows",
                 cpuCores: 8, totalMemoryBytes: 8_000_000_000, token: joinToken)

    // Capture what the command bus writes down the node's stream.
    let captured = MsgBox()
    bus.attach("node-a") { m in captured.set(m) }

    let taskID = reg.submitTask(nodeID: "node-a", command: "demo-burn.ps1", args: [],
                                memoryCapBytes: 1_000_000_000, cpuCapPercent: 50, bus: bus)
    check("task request routes to the node", taskID != nil)
    if let msg = captured.value, case .runTask(let rt)? = msg.payload {
        print("  routed -> RunTask(task=\(rt.taskID), mem=\(rt.limits.memoryLimitBytes), cpu=\(rt.limits.cpuPercent)%)")
        check("routed RunTask carries task id", rt.taskID == taskID)
        check("routed RunTask carries mem + cpu caps",
              rt.limits.memoryLimitBytes == 1_000_000_000 && rt.limits.cpuPercent == 50)
    } else {
        check("routed RunTask carries task id", false)
        check("routed RunTask carries mem + cpu caps", false)
    }

    print("== Allocation slice (Phase 5a) ==")
    let allocs = reg.allocations(forNode: "node-a")
    if let a = allocs.first {
        print("  running task -> slice cpu=\(a.cpuFraction) mem=\(a.memoryFraction) of node")
    }
    check("running task is a carved allocation slice",
          allocs.count == 1
          && abs(allocs[0].cpuFraction - 0.5) < 0.001
          && abs(allocs[0].memoryFraction - 0.125) < 0.001)

    // Simulate the agent's TaskStatus reply.
    if let tid = taskID { reg.applyTaskStatus(taskID: tid, state: .exited, exitCode: 0) }
    let done = taskID.flatMap { reg.tasks[$0] }
    print("  after TaskStatus -> state=\(done?.state.rawValue ?? "?") exit=\(done?.exitCode.map(String.init) ?? "?")")
    check("TaskStatus produces state + exit code", done?.state == .exited && done?.exitCode == 0)
    check("finished task no longer allocates a slice", reg.allocations(forNode: "node-a").isEmpty)

    print("== Persistence + reconnect (Phase 5b/5c) ==")
    let store = InMemoryPersistenceStore()
    let r1 = NodeRegistry(staleAfter: 5, joinToken: "tok-123", store: store)
    r1.logger = { _ in }
    r1.register(nodeID: "node-a", hostname: "win-a", os: "Windows",
                cpuCores: 8, totalMemoryBytes: 8_000_000_000, token: "tok-123")
    r1.revoke(nodeID: "node-b")

    // Simulated app restart: a fresh registry backed by the same store.
    let r2 = NodeRegistry(staleAfter: 5, joinToken: "default-would-be-overridden", store: store)
    r2.logger = { _ in }
    check("known node reloads after restart", r2.nodes["node-a"] != nil)
    check("join token persists", r2.joinToken == "tok-123")
    check("per-node token persists", r2.tokens["node-a"] == "tok-123")
    check("revoked id persists", r2.revokedIDs.contains("node-b"))
    check("reloaded node starts offline", r2.nodes["node-a"]?.connected == false)

    // Reconnect end to end: the agent redials, the known node flips online.
    r2.register(nodeID: "node-a", hostname: "win-a", os: "Windows",
                cpuCores: 8, totalMemoryBytes: 8_000_000_000, token: "tok-123")
    check("node reconnects and flips online", r2.nodes["node-a"]?.connected == true)

    print(failures == 0 ? "\nSELF-TEST: ALL CHECKS PASSED" : "\nSELF-TEST: \(failures) CHECK(S) FAILED")
    return failures == 0
}

/// Headless end-to-end demo of RunTask (Phase 4a): once a node connects, dispatch
/// a real task over the live gRPC stream, then print the streamed TaskLog and the
/// final TaskStatus/exit code. On macOS the agent runs the process directly (no
/// Job Object); the routing + log + status path is identical to Windows.
@MainActor
public func runHeadlessDemoTask(registry: NodeRegistry, bus: CommandBus) async {
    var nodeID: String?
    for _ in 0..<300 {
        if let id = bus.connectedNodeIDs.first { nodeID = id; break }
        try? await Task.sleep(for: .milliseconds(100))
    }
    guard let nodeID else { print("[demo] no node connected; skipping demo task"); return }
    print("[demo] node \(nodeID) connected — dispatching demo RunTask (mem cap 1GB, cpu cap 50%)")

    guard let taskID = registry.submitTask(
        nodeID: nodeID, command: "sh",
        args: ["-c", "echo hello from NEEMA task; echo second line; exit 7"],
        memoryCapBytes: 1_000_000_000, cpuCapPercent: 50, bus: bus
    ) else { print("[demo] dispatch failed"); return }

    print("[demo] dispatched task \(taskID)")
    for _ in 0..<300 {
        if let t = registry.tasks[taskID],
           t.state == .exited || t.state == .failed || t.state == .killed {
            print("[demo] TaskLog (streamed back): \(t.log.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "\n", with: " | "))")
            print("[demo] TaskStatus: state=\(t.state.rawValue) exitCode=\(t.exitCode.map(String.init) ?? "nil")")
            return
        }
        try? await Task.sleep(for: .milliseconds(100))
    }
    print("[demo] task did not finish in time")
}

/// Captures the latest ServerMessage the command bus writes (for routing checks).
private final class MsgBox: @unchecked Sendable {
    private let lock = NSLock()
    private var msg: Neema_V1_ServerMessage?
    func set(_ m: Neema_V1_ServerMessage) { lock.withLock { msg = m } }
    var value: Neema_V1_ServerMessage? { lock.withLock { msg } }
}

/// Thread-safe collector so the `@Sendable` command runner can record calls.
private final class ToolLog: @unchecked Sendable {
    private let lock = NSLock()
    private var tools: [String] = []
    func add(_ s: String) { lock.withLock { tools.append(s) } }
    var value: [String] { lock.withLock { tools } }
}

private func describe(_ d: Enrollment.Decision) -> String {
    switch d {
    case .accepted(let id): return "ACCEPTED (node=\(id))"
    case .rejected(let reason): return "REJECTED (\(reason))"
    }
}

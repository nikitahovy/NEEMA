import Foundation
import Observation

/// The dashboard's source of truth: the set of nodes the master app knows about,
/// updated live from the gRPC stream. `@Observable` so SwiftUI views re-render as
/// telemetry arrives; `@MainActor` so mutation is serialized on the main thread
/// (and the type is implicitly Sendable for the gRPC handlers to hold).
@MainActor
@Observable
public final class NodeRegistry {
    struct Node: Identifiable, Sendable {
        let id: String            // node_id
        var hostname: String
        var os: String
        var cpuCores: Int
        var totalMemoryBytes: UInt64

        // Live gauges (from Telemetry).
        var cpuPercent: Double
        var usedMemoryBytes: UInt64
        var diskFreeBytes: UInt64
        var diskTotalBytes: UInt64

        var lastSeen: Date
        var connected: Bool

        /// 0...1 fractions for the dashboard bars.
        var cpuFraction: Double { min(max(cpuPercent / 100, 0), 1) }
        var memoryFraction: Double {
            totalMemoryBytes == 0 ? 0 : min(Double(usedMemoryBytes) / Double(totalMemoryBytes), 1)
        }
        var diskFraction: Double {
            guard diskTotalBytes > 0 else { return 0 }
            let used = diskTotalBytes >= diskFreeBytes ? diskTotalBytes - diskFreeBytes : 0
            return min(Double(used) / Double(diskTotalBytes), 1)
        }
    }

    /// A node is considered disconnected if no telemetry arrives within this window.
    let staleAfter: TimeInterval

    private(set) var nodes: [String: Node] = [:]

    /// Node ids that have been revoked. Future join attempts for these are refused.
    private(set) var revokedIDs: Set<String> = []

    /// Tasks dispatched to nodes, keyed by task id.
    private(set) var tasks: [String: TaskRecord] = [:]

    /// The server join token + per-node presented tokens (persisted).
    private(set) var joinToken: String
    private(set) var tokens: [String: String] = [:]

    /// Backing store for persistence (nil = ephemeral).
    private let store: PersistenceStore?

    /// Stable ordering for the UI.
    var sortedNodes: [Node] { nodes.values.sorted { $0.hostname < $1.hostname } }

    /// Optional sink for log lines (headless proof captures these). Defaults to
    /// stdout so both the GUI app and the headless runner narrate state changes.
    var logger: @MainActor (String) -> Void = { print($0) }

    public init(staleAfter: TimeInterval = 5, joinToken: String = "dev-token", store: PersistenceStore? = nil) {
        self.staleAfter = staleAfter
        self.joinToken = joinToken
        self.store = store
        if let snapshot = store?.load() {
            reload(from: snapshot)
        }
    }

    /// Restore known nodes/tokens/revoked-ids as "known but offline" so they
    /// reconnect (5c) when their agent redials.
    private func reload(from state: PersistedState) {
        if !state.joinToken.isEmpty { joinToken = state.joinToken }
        revokedIDs = Set(state.revokedIDs)
        tokens = state.tokens
        for pn in state.nodes {
            nodes[pn.id] = Node(
                id: pn.id, hostname: pn.hostname, os: pn.os, cpuCores: pn.cpuCores,
                totalMemoryBytes: pn.totalMemoryBytes, cpuPercent: 0, usedMemoryBytes: 0,
                diskFreeBytes: 0, diskTotalBytes: 0, lastSeen: .distantPast, connected: false
            )
        }
        logger("[registry] reloaded \(nodes.count) known node(s), \(revokedIDs.count) revoked")
    }

    /// Persist the current known-node set / tokens / revoked ids.
    private func persist() {
        guard let store else { return }
        let snapshot = PersistedState(
            joinToken: joinToken,
            revokedIDs: Array(revokedIDs),
            tokens: tokens,
            nodes: nodes.values.map {
                PersistedNode(id: $0.id, hostname: $0.hostname, os: $0.os,
                              cpuCores: $0.cpuCores, totalMemoryBytes: $0.totalMemoryBytes)
            }
        )
        store.save(snapshot)
    }

    /// A node (re)joined: create or refresh its static description, mark it up.
    func register(nodeID: String, hostname: String, os: String, cpuCores: Int,
                  totalMemoryBytes: UInt64, token: String = "") {
        let reconnecting = nodes[nodeID].map { !$0.connected } ?? false
        var node = nodes[nodeID] ?? Node(
            id: nodeID, hostname: hostname, os: os, cpuCores: cpuCores,
            totalMemoryBytes: totalMemoryBytes, cpuPercent: 0, usedMemoryBytes: 0,
            diskFreeBytes: 0, diskTotalBytes: 0, lastSeen: Date(), connected: true
        )
        node.hostname = hostname
        node.os = os
        node.cpuCores = cpuCores
        node.totalMemoryBytes = totalMemoryBytes
        node.connected = true
        node.lastSeen = Date()
        nodes[nodeID] = node
        if !token.isEmpty { tokens[nodeID] = token }
        logger("[registry] \(reconnecting ? "RECONNECT" : "CONNECT") \(hostname) [\(nodeID)] cores=\(cpuCores) ram=\(totalMemoryBytes) bytes")
        persist()
    }

    /// A telemetry sample arrived: update live gauges + last-seen, mark up.
    func applyTelemetry(
        nodeID: String, cpuPercent: Double, usedMemoryBytes: UInt64,
        totalMemoryBytes: UInt64, diskFreeBytes: UInt64, diskTotalBytes: UInt64
    ) {
        var node = nodes[nodeID] ?? Node(
            id: nodeID, hostname: nodeID, os: "", cpuCores: 0,
            totalMemoryBytes: totalMemoryBytes, cpuPercent: 0, usedMemoryBytes: 0,
            diskFreeBytes: 0, diskTotalBytes: 0, lastSeen: Date(), connected: true
        )
        node.cpuPercent = cpuPercent
        node.usedMemoryBytes = usedMemoryBytes
        if totalMemoryBytes > 0 { node.totalMemoryBytes = totalMemoryBytes }
        node.diskFreeBytes = diskFreeBytes
        node.diskTotalBytes = diskTotalBytes
        node.lastSeen = Date()
        node.connected = true
        nodes[nodeID] = node
        logger(String(
            format: "[registry] TELEMETRY %@ cpu=%.1f%% mem=%llu/%llu disk_free=%llu/%llu -> connected=%@",
            node.hostname, cpuPercent, usedMemoryBytes, node.totalMemoryBytes,
            diskFreeBytes, diskTotalBytes, node.connected ? "true" : "false"
        ))
    }

    /// The stream for this node closed: grey it out immediately.
    func markDisconnected(nodeID: String) {
        guard var node = nodes[nodeID], node.connected else { return }
        node.connected = false
        nodes[nodeID] = node
        logger("[registry] DISCONNECT \(node.hostname) [\(nodeID)] (stream closed)")
    }

    /// Heartbeat sweep: flip nodes to disconnected if their last-seen is stale.
    /// Returns the ids that changed (handy for tests).
    @discardableResult
    func sweep(now: Date = Date()) -> [String] {
        var changed: [String] = []
        for (id, var node) in nodes where node.connected {
            if now.timeIntervalSince(node.lastSeen) > staleAfter {
                node.connected = false
                nodes[id] = node
                changed.append(id)
                logger(String(
                    format: "[registry] DISCONNECT %@ [%@] (last-seen %.1fs ago)",
                    node.hostname, id, now.timeIntervalSince(node.lastSeen)
                ))
            }
        }
        return changed
    }

    /// Revoke a node: drop it from the dashboard and refuse its future reconnects.
    /// The `Enrollment` policy consults `revokedIDs` on every join attempt.
    public func revoke(nodeID: String) {
        revokedIDs.insert(nodeID)
        nodes[nodeID] = nil
        tokens[nodeID] = nil
        logger("[registry] REVOKE \(nodeID) — dropped; future reconnects refused")
        persist()
    }

    /// Snapshot of revoked ids (for the enrollment policy / tests).
    func revokedSnapshot() -> Set<String> { revokedIDs }

    // MARK: - Tasks (Phase 4/5)

    /// Dispatch a task to a node over the command bus and start tracking it.
    /// Returns the new task id (nil if the node isn't connected).
    @discardableResult
    func submitTask(
        nodeID: String, taskID: String = UUID().uuidString,
        command: String, args: [String] = [], workingDir: String = "",
        memoryCapBytes: UInt64, cpuCapPercent: UInt32, bus: CommandBus
    ) -> String? {
        var runTask = Neema_V1_RunTask()
        runTask.taskID = taskID
        runTask.command = command
        runTask.args = args
        runTask.workingDir = workingDir
        var limits = Neema_V1_ResourceLimits()
        limits.memoryLimitBytes = memoryCapBytes
        limits.cpuPercent = cpuCapPercent
        runTask.limits = limits

        var message = Neema_V1_ServerMessage()
        message.payload = .runTask(runTask)
        let delivered = bus.send(nodeID, message)

        tasks[taskID] = TaskRecord(
            id: taskID, nodeID: nodeID, command: command,
            memoryCapBytes: memoryCapBytes, cpuCapPercent: cpuCapPercent,
            state: delivered ? .running : .failed,
            exitCode: nil, log: "", createdAt: Date()
        )
        logger("[registry] RUNTASK \(taskID) -> \(nodeID): \(command) (\(delivered ? "sent" : "node offline"))")
        return delivered ? taskID : nil
    }

    /// Append streamed stdout/stderr to a task's log.
    func applyTaskLog(taskID: String, data: Data) {
        guard var task = tasks[taskID] else { return }
        task.log += String(decoding: data, as: UTF8.self)
        tasks[taskID] = task
    }

    /// Update a task's state + exit code from a TaskStatus message.
    func applyTaskStatus(taskID: String, state: TaskRecord.State, exitCode: Int32?) {
        guard var task = tasks[taskID] else { return }
        task.state = state
        if let exitCode { task.exitCode = exitCode }
        tasks[taskID] = task
        logger("[registry] TASKSTATUS \(taskID) -> \(state.rawValue)\(exitCode.map { " exit=\($0)" } ?? "")")
    }

    /// Tasks for a node, newest first (for the UI).
    func tasks(forNode nodeID: String) -> [TaskRecord] {
        tasks.values.filter { $0.nodeID == nodeID }.sorted { $0.createdAt > $1.createdAt }
    }

    /// Carved allocation slices for a node's currently-running tasks (5a).
    func allocations(forNode nodeID: String) -> [Allocation] {
        let total = nodes[nodeID]?.totalMemoryBytes ?? 0
        return tasks.values
            .filter { $0.nodeID == nodeID && $0.isRunning }
            .sorted { $0.createdAt < $1.createdAt }
            .map { t in
                Allocation(
                    id: t.id, label: t.command,
                    cpuFraction: min(Double(t.cpuCapPercent) / 100, 1),
                    memoryFraction: total > 0 ? min(Double(t.memoryCapBytes) / Double(total), 1) : 0,
                    memoryCapBytes: t.memoryCapBytes, cpuCapPercent: t.cpuCapPercent
                )
            }
    }
}

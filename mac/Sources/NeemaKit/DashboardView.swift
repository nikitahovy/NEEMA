import SwiftUI

/// The NEEMA dashboard: one card per node with live CPU / RAM / disk bars, a
/// carved allocation bar (per-task slices), task logs + status, and the adopt /
/// revoke / run-task controls. Connected nodes are full colour; disconnected
/// (stale) nodes grey out with a last-seen timestamp.
public struct DashboardView: View {
    let registry: NodeRegistry
    let bus: CommandBus
    let macAddress: String
    let joinToken: String

    @State private var showingAdopt = false

    public init(registry: NodeRegistry, bus: CommandBus,
                macAddress: String = "http://127.0.0.1:50151", joinToken: String = "dev-token") {
        self.registry = registry
        self.bus = bus
        self.macAddress = macAddress
        self.joinToken = joinToken
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            Divider()
            if registry.sortedNodes.isEmpty {
                emptyState
            } else {
                ScrollView {
                    LazyVStack(spacing: 12) {
                        ForEach(registry.sortedNodes) { node in
                            NodeCard(node: node, registry: registry, bus: bus) {
                                registry.revoke(nodeID: node.id)
                            }
                        }
                    }
                    .padding(16)
                }
            }
        }
        .frame(minWidth: 480, minHeight: 400)
        .sheet(isPresented: $showingAdopt) {
            AdoptSheet(macAddress: macAddress, joinToken: joinToken)
        }
    }

    private var header: some View {
        HStack(spacing: 10) {
            Image(systemName: "server.rack").font(.title2)
            Text("NEEMA").font(.title2.bold())
            Spacer()
            let up = registry.sortedNodes.filter(\.connected).count
            Text("\(up)/\(registry.sortedNodes.count) online")
                .font(.callout).foregroundStyle(.secondary)
            Button { showingAdopt = true } label: {
                Label("Adopt device", systemImage: "plus.circle")
            }
        }
        .padding(16)
    }

    private var emptyState: some View {
        VStack(spacing: 8) {
            Image(systemName: "point.3.connected.trianglepath.dotted")
                .font(.system(size: 40)).foregroundStyle(.secondary)
            Text("No nodes adopted yet").foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// A single node's card.
struct NodeCard: View {
    let node: NodeRegistry.Node
    let registry: NodeRegistry
    let bus: CommandBus
    var onRevoke: () -> Void = {}

    @State private var showingRunTask = false

    private var allocations: [Allocation] { registry.allocations(forNode: node.id) }
    private var tasks: [TaskRecord] { registry.tasks(forNode: node.id) }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Circle().fill(node.connected ? Color.green : Color.secondary)
                    .frame(width: 10, height: 10)
                Text(node.hostname).font(.headline)
                Spacer()
                Text(node.connected ? "online" : "offline · \(lastSeen)")
                    .font(.caption).foregroundStyle(.secondary)
                Button { showingRunTask = true } label: { Image(systemName: "play.circle") }
                    .buttonStyle(.borderless).help("Run task").disabled(!node.connected)
                Button(role: .destructive, action: onRevoke) { Image(systemName: "xmark.circle") }
                    .buttonStyle(.borderless).help("Revoke node")
            }

            MetricBar(label: "CPU", value: node.cpuFraction,
                      detail: String(format: "%.0f%%", node.cpuPercent), tint: .blue)
            MetricBar(label: "RAM", value: node.memoryFraction,
                      detail: "\(bytes(node.usedMemoryBytes)) / \(bytes(node.totalMemoryBytes))", tint: .purple)
            MetricBar(label: "Disk", value: node.diskFraction,
                      detail: "\(bytes(node.diskFreeBytes)) free of \(bytes(node.diskTotalBytes))", tint: .teal)

            if !allocations.isEmpty {
                AllocationBar(allocations: allocations)
            }
            if !tasks.isEmpty {
                TaskList(tasks: tasks)
            }
        }
        .padding(14)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 12))
        .opacity(node.connected ? 1 : 0.5)
        .sheet(isPresented: $showingRunTask) {
            RunTaskSheet(nodeID: node.id, hostname: node.hostname, registry: registry, bus: bus)
        }
    }

    private var lastSeen: String {
        guard node.lastSeen != .distantPast else { return "never" }
        return "\(Int(Date().timeIntervalSince(node.lastSeen)))s ago"
    }
    private func bytes(_ v: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(v), countStyle: .memory)
    }
}

/// A labelled horizontal usage bar.
struct MetricBar: View {
    let label: String
    let value: Double
    let detail: String
    let tint: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(label).font(.caption.bold())
                Spacer()
                Text(detail).font(.caption).foregroundStyle(.secondary)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(.quaternary)
                    Capsule().fill(tint.gradient)
                        .frame(width: max(0, min(1, value)) * geo.size.width)
                }
            }
            .frame(height: 8)
        }
    }
}

/// The node's CPU capacity carved into per-task allocation slices (Phase 5a).
struct AllocationBar: View {
    let allocations: [Allocation]

    private static let palette: [Color] = [.orange, .pink, .indigo, .mint, .brown, .cyan]

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text("Allocated CPU").font(.caption.bold())
                Spacer()
                Text("\(allocations.count) task\(allocations.count == 1 ? "" : "s")")
                    .font(.caption).foregroundStyle(.secondary)
            }
            GeometryReader { geo in
                HStack(spacing: 1) {
                    ForEach(Array(allocations.enumerated()), id: \.element.id) { idx, alloc in
                        RoundedRectangle(cornerRadius: 2)
                            .fill(Self.palette[idx % Self.palette.count].gradient)
                            .frame(width: max(2, alloc.cpuFraction * geo.size.width))
                            .help("\(alloc.label): \(alloc.cpuCapPercent)% CPU, \(gb(alloc.memoryCapBytes)) GB")
                    }
                    Spacer(minLength: 0)
                }
            }
            .frame(height: 10)
        }
    }
    private func gb(_ b: UInt64) -> String { String(format: "%.1f", Double(b) / 1_000_000_000) }
}

/// Recent tasks for a node with state, exit code, and a log disclosure.
struct TaskList: View {
    let tasks: [TaskRecord]

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(tasks) { task in
                DisclosureGroup {
                    if !task.log.isEmpty {
                        Text(task.log)
                            .font(.system(.caption2, design: .monospaced))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    } else {
                        Text("no output yet").font(.caption2).foregroundStyle(.secondary)
                    }
                } label: {
                    HStack(spacing: 6) {
                        StateBadge(state: task.state)
                        Text(task.command).font(.caption).lineLimit(1)
                        Spacer()
                        if let code = task.exitCode {
                            Text("exit \(code)").font(.caption2)
                                .foregroundStyle(code == 0 ? .green : .red)
                        }
                    }
                }
            }
        }
    }
}

struct StateBadge: View {
    let state: TaskRecord.State
    var body: some View {
        Text(state.rawValue.uppercased())
            .font(.system(size: 9, weight: .bold))
            .padding(.horizontal, 5).padding(.vertical, 2)
            .background(color.opacity(0.25), in: Capsule())
            .foregroundStyle(color)
    }
    private var color: Color {
        switch state {
        case .running, .pending: return .blue
        case .exited: return .green
        case .failed, .killed: return .red
        }
    }
}

/// "Run task" sheet: command + memory (GB) + CPU (%) caps, sent down the node's
/// OpenStream via the CommandBus.
struct RunTaskSheet: View {
    let nodeID: String
    let hostname: String
    let registry: NodeRegistry
    let bus: CommandBus

    @Environment(\.dismiss) private var dismiss
    @State private var command = "powershell"
    @State private var argsText = "-ExecutionPolicy Bypass -File C:\\NEEMA\\demo-burn.ps1"
    @State private var memoryGB = 1.0
    @State private var cpuPercent = 50.0

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Run task on \(hostname)").font(.title3.bold())
            Grid(alignment: .leading, verticalSpacing: 8) {
                GridRow {
                    Text("Command").foregroundStyle(.secondary)
                    TextField("powershell", text: $command).textFieldStyle(.roundedBorder)
                }
                GridRow {
                    Text("Arguments").foregroundStyle(.secondary)
                    TextField("args", text: $argsText).textFieldStyle(.roundedBorder)
                }
            }
            HStack {
                Text("Memory cap").foregroundStyle(.secondary)
                Slider(value: $memoryGB, in: 0.5...16, step: 0.5)
                Text(String(format: "%.1f GB", memoryGB)).monospacedDigit().frame(width: 60)
            }
            HStack {
                Text("CPU cap").foregroundStyle(.secondary)
                Slider(value: $cpuPercent, in: 5...100, step: 5)
                Text(String(format: "%.0f%%", cpuPercent)).monospacedDigit().frame(width: 60)
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Run") { run(); dismiss() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(command.isEmpty)
            }
        }
        .padding(20)
        .frame(width: 480)
    }

    private func run() {
        let args = argsText.split(separator: " ").map(String.init)
        registry.submitTask(
            nodeID: nodeID, command: command, args: args,
            memoryCapBytes: UInt64(memoryGB * 1_000_000_000),
            cpuCapPercent: UInt32(cpuPercent), bus: bus
        )
    }
}

/// "Adopt device" sheet: collect the Windows host + credentials, then run the
/// SSH bootstrap that installs the agent as a service.
struct AdoptSheet: View {
    let macAddress: String
    let joinToken: String

    @Environment(\.dismiss) private var dismiss
    @State private var host = ""
    @State private var username = "Administrator"
    @State private var identityFile = ""
    @State private var agentExe = ""
    @State private var status = ""
    @State private var busy = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Adopt Windows device").font(.title3.bold())
            Grid(alignment: .leading, verticalSpacing: 8) {
                row("Host / IP") { TextField("192.168.1.42", text: $host) }
                row("Username") { TextField("Administrator", text: $username) }
                row("SSH key") { TextField("~/.ssh/id_ed25519 (optional)", text: $identityFile) }
                row("Agent .exe") { TextField("path to neema-agent.exe", text: $agentExe) }
            }
            Text("Node will phone home to \(macAddress)").font(.caption).foregroundStyle(.secondary)
            if !status.isEmpty {
                Text(status).font(.caption).foregroundStyle(status.hasPrefix("✓") ? .green : .red)
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button(busy ? "Adopting…" : "Adopt") { adopt() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(busy || host.isEmpty || agentExe.isEmpty)
            }
        }
        .padding(20)
        .frame(width: 460)
    }

    private func row(_ label: String, @ViewBuilder _ field: () -> some View) -> some View {
        GridRow {
            Text(label).gridColumnAlignment(.trailing).foregroundStyle(.secondary)
            field().textFieldStyle(.roundedBorder)
        }
    }

    private func adopt() {
        busy = true
        status = ""
        let target = AdoptDevice.Target(
            host: host, username: username,
            identityFile: identityFile.isEmpty ? nil : (identityFile as NSString).expandingTildeInPath
        )
        let plan = AdoptDevice.Plan(
            macAddress: macAddress, joinToken: joinToken,
            localAgentExe: (agentExe as NSString).expandingTildeInPath
        )
        Task {
            do {
                try await Task.detached(priority: .userInitiated) {
                    try AdoptDevice().adopt(target: target, plan: plan)
                }.value
                status = "✓ Installed on \(host) — node will appear when it connects."
            } catch {
                status = "\(error)"
            }
            busy = false
        }
    }
}

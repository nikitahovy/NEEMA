import Foundation

/// A task the Mac dispatched to a node, tracked through its lifecycle. Logs
/// accumulate from TaskLog; `state`/`exitCode` come from TaskStatus.
public struct TaskRecord: Identifiable, Sendable {
    public enum State: String, Sendable {
        case pending, running, exited, failed, killed
    }

    public let id: String        // task_id
    public let nodeID: String
    public var command: String
    public var memoryCapBytes: UInt64
    public var cpuCapPercent: UInt32
    public var state: State
    public var exitCode: Int32?
    public var log: String
    public var createdAt: Date

    public var isRunning: Bool { state == .running || state == .pending }
}

/// A carved slice of a node's resources reserved for a running task — the model
/// behind the dashboard's per-task allocation segments.
public struct Allocation: Identifiable, Sendable {
    public let id: String        // task_id
    public let label: String     // command
    public let cpuFraction: Double      // 0...1 of the node's CPU
    public let memoryFraction: Double   // 0...1 of the node's RAM
    public let memoryCapBytes: UInt64
    public let cpuCapPercent: UInt32
}

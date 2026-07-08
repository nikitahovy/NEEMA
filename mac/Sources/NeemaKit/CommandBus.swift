import Foundation

/// Routes Mac→agent commands (RunTask / CancelTask) to the right node's open
/// `OpenStream`. When a node's stream opens, `ControlService` attaches a writer
/// that yields `ServerMessage`s into that stream; the dashboard sends commands
/// by node id without knowing anything about the underlying gRPC writer.
@MainActor
public final class CommandBus {
    private var writers: [String: @Sendable (Neema_V1_ServerMessage) -> Void] = [:]

    public init() {}

    /// Attach a node's outbound writer (called when its stream opens).
    func attach(_ nodeID: String, _ writer: @escaping @Sendable (Neema_V1_ServerMessage) -> Void) {
        writers[nodeID] = writer
    }

    /// Detach when the stream closes.
    func detach(_ nodeID: String) {
        writers[nodeID] = nil
    }

    /// Send a command to a node. Returns false if the node isn't connected.
    @discardableResult
    func send(_ nodeID: String, _ message: Neema_V1_ServerMessage) -> Bool {
        guard let writer = writers[nodeID] else { return false }
        writer(message)
        return true
    }

    /// Node ids with a live outbound stream.
    public var connectedNodeIDs: Set<String> { Set(writers.keys) }
}

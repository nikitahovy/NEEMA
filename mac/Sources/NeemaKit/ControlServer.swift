import Foundation
import GRPCCore
import GRPCNIOTransportHTTP2

/// Hosts the grpc-swift server that agents dial into, plus the heartbeat sweep
/// that greys out nodes which stop sending telemetry. Managed alongside the app
/// lifecycle (started from a SwiftUI `.task`) or by the headless runner.
public struct ControlServer {
    let registry: NodeRegistry
    let bus: CommandBus
    let port: Int
    let joinToken: String

    public init(registry: NodeRegistry, bus: CommandBus, port: Int = 50151, joinToken: String = "dev-token") {
        self.registry = registry
        self.bus = bus
        self.port = port
        self.joinToken = joinToken
    }

    /// Serve until the task is cancelled. Runs the gRPC server and the last-seen
    /// sweep concurrently.
    public func run() async throws {
        let transport = HTTP2ServerTransport.Posix(
            address: .ipv4(host: "0.0.0.0", port: port),
            transportSecurity: .plaintext
        )
        let server = GRPCServer(
            transport: transport,
            services: [ControlService(joinToken: joinToken, registry: registry, bus: bus)]
        )

        let registry = self.registry
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask { [server] in try await server.serve() }
            group.addTask { [server] in
                // Heartbeat sweep; on cancellation, gracefully stop the server.
                do {
                    while !Task.isCancelled {
                        try await Task.sleep(for: .seconds(1))
                        await registry.sweep()
                    }
                } catch {
                    server.beginGracefulShutdown()
                    throw error
                }
            }
            // When either task finishes/throws, cancel the rest (cancelling the
            // sweep task triggers graceful shutdown of the server).
            _ = try await group.next()
            group.cancelAll()
        }
    }
}

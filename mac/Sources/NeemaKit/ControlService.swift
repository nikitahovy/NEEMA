import Foundation
import GRPCCore
import GRPCProtobuf

/// Implementation of the generated NEEMA gRPC server stub. Every join attempt is
/// authorized through `Enrollment`; an authorized stream is attached to the
/// `CommandBus` so the dashboard can push RunTask/CancelTask down it, while
/// TaskLog/TaskStatus flow back up into the `NodeRegistry`.
struct ControlService: Neema_V1_NeemaControl.SimpleServiceProtocol {
    let enrollment: Enrollment
    let registry: NodeRegistry
    let bus: CommandBus

    init(joinToken: String, registry: NodeRegistry, bus: CommandBus) {
        self.enrollment = Enrollment(joinToken: joinToken)
        self.registry = registry
        self.bus = bus
    }

    // Unary enrollment handshake (Mac <- agent).
    func register(
        request: Neema_V1_RegisterRequest,
        context: GRPCCore.ServerContext
    ) async throws -> Neema_V1_RegisterResponse {
        let node = request.node
        let revoked = await registry.revokedSnapshot()
        let decision = enrollment.authorize(
            presentedToken: request.joinToken, requestedNodeID: node.nodeID,
            hostname: node.hostname, revoked: revoked
        )
        var response = Neema_V1_RegisterResponse()
        switch decision {
        case .accepted(let id):
            await registry.register(
                nodeID: id, hostname: node.hostname, os: node.os,
                cpuCores: Int(node.cpuCores), totalMemoryBytes: node.totalMemoryBytes,
                token: request.joinToken
            )
            response.accepted = true
            response.assignedNodeID = id
        case .rejected(let reason):
            response.accepted = false
            response.reason = reason
        }
        return response
    }

    // The single bidirectional stream. Outbound ServerMessages (register ack +
    // dashboard commands) are funnelled through one AsyncStream so there is a
    // single writer; inbound telemetry/logs/status update the registry.
    func openStream(
        request: GRPCCore.RPCAsyncSequence<Neema_V1_AgentMessage, any Swift.Error>,
        response: GRPCCore.RPCWriter<Neema_V1_ServerMessage>,
        context: GRPCCore.ServerContext
    ) async throws {
        let (outbound, continuation) = AsyncStream.makeStream(of: Neema_V1_ServerMessage.self)
        let writer = Task {
            for await message in outbound {
                try? await response.write(message)
            }
        }
        defer { writer.cancel() }

        var authorizedNodeID: String?
        do {
            for try await message in request {
                switch message.payload {
                case .register(let reg):
                    let node = reg.node
                    let revoked = await registry.revokedSnapshot()
                    let decision = enrollment.authorize(
                        presentedToken: reg.joinToken, requestedNodeID: node.nodeID,
                        hostname: node.hostname, revoked: revoked
                    )
                    guard case .accepted(let id) = decision else {
                        continuation.finish()
                        throw RPCError(code: .unauthenticated, message: decision.rejectionReason ?? "unauthorized")
                    }
                    authorizedNodeID = id
                    await registry.register(
                        nodeID: id, hostname: node.hostname, os: node.os,
                        cpuCores: Int(node.cpuCores), totalMemoryBytes: node.totalMemoryBytes,
                        token: reg.joinToken
                    )
                    // Attach this stream so the dashboard can send it commands.
                    await bus.attach(id) { msg in continuation.yield(msg) }

                    var reply = Neema_V1_ServerMessage()
                    var regResp = Neema_V1_RegisterResponse()
                    regResp.accepted = true
                    regResp.assignedNodeID = id
                    reply.payload = .registerResponse(regResp)
                    continuation.yield(reply)

                case .telemetry(let t):
                    guard let id = authorizedNodeID else {
                        throw RPCError(code: .unauthenticated, message: "telemetry before registration")
                    }
                    await registry.applyTelemetry(
                        nodeID: id, cpuPercent: t.cpuPercent,
                        usedMemoryBytes: t.usedMemoryBytes, totalMemoryBytes: t.totalMemoryBytes,
                        diskFreeBytes: t.diskFreeBytes, diskTotalBytes: t.diskTotalBytes
                    )

                case .taskLog(let l):
                    guard authorizedNodeID != nil else { continue }
                    await registry.applyTaskLog(taskID: l.taskID, data: l.data)

                case .taskStatus(let s):
                    guard authorizedNodeID != nil else { continue }
                    await registry.applyTaskStatus(
                        taskID: s.taskID, state: mapState(s.state), exitCode: s.exitCode
                    )

                case .none:
                    break
                }
            }
        } catch {
            continuation.finish()
            if let id = authorizedNodeID {
                await bus.detach(id)
                await registry.markDisconnected(nodeID: id)
            }
            throw error
        }

        continuation.finish()
        if let id = authorizedNodeID {
            await bus.detach(id)
            await registry.markDisconnected(nodeID: id)
        }
    }

    private func mapState(_ s: Neema_V1_TaskStatus.State) -> TaskRecord.State {
        switch s {
        case .pending: return .pending
        case .running: return .running
        case .exited: return .exited
        case .failed: return .failed
        case .killed: return .killed
        default: return .pending
        }
    }
}

private extension Enrollment.Decision {
    var rejectionReason: String? {
        if case .rejected(let reason) = self { return reason }
        return nil
    }
}

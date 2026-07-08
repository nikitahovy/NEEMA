import Foundation

/// Pure enrollment/authorization policy for the control plane. Both the unary
/// `Register` RPC and the `OpenStream` bidi handshake run every join attempt
/// through `authorize`, so this is the single source of truth for who may join.
/// Kept free of gRPC types so it is deterministically unit-testable.
public struct Enrollment: Sendable {
    /// The join token an agent must present. An empty server token means "no one
    /// may join" (fail closed) rather than "anyone may join".
    public let joinToken: String

    public init(joinToken: String) {
        self.joinToken = joinToken
    }

    public enum Decision: Equatable, Sendable {
        case accepted(nodeID: String)
        case rejected(reason: String)

        public var isAccepted: Bool {
            if case .accepted = self { return true }
            return false
        }
    }

    /// Decide whether a join attempt is allowed.
    /// - Parameters:
    ///   - presentedToken: token the agent sent.
    ///   - requestedNodeID: node id the agent claims (falls back to hostname).
    ///   - hostname: agent hostname (used as the id when none is supplied).
    ///   - revoked: node ids that have been revoked and must be refused.
    public func authorize(
        presentedToken: String,
        requestedNodeID: String,
        hostname: String,
        revoked: Set<String>
    ) -> Decision {
        let id = requestedNodeID.isEmpty ? hostname : requestedNodeID

        guard !joinToken.isEmpty else {
            return .rejected(reason: "server has no join token configured")
        }
        guard !presentedToken.isEmpty else {
            return .rejected(reason: "missing join token")
        }
        guard presentedToken == joinToken else {
            return .rejected(reason: "invalid join token")
        }
        guard !revoked.contains(id) else {
            return .rejected(reason: "node revoked")
        }
        return .accepted(nodeID: id)
    }
}

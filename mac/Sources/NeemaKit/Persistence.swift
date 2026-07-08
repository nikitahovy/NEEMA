import Foundation

/// Snapshot of what must survive app restarts: known nodes, the join token(s),
/// and revoked node ids. Reconnect handling reloads these as "known but offline"
/// nodes that flip back online when their agent redials.
public struct PersistedState: Codable, Sendable, Equatable {
    public var joinToken: String
    public var revokedIDs: [String]
    public var tokens: [String: String]     // node id -> presented token
    public var nodes: [PersistedNode]

    public init(joinToken: String = "", revokedIDs: [String] = [],
                tokens: [String: String] = [:], nodes: [PersistedNode] = []) {
        self.joinToken = joinToken
        self.revokedIDs = revokedIDs
        self.tokens = tokens
        self.nodes = nodes
    }
}

public struct PersistedNode: Codable, Sendable, Equatable {
    public var id: String
    public var hostname: String
    public var os: String
    public var cpuCores: Int
    public var totalMemoryBytes: UInt64
}

/// Abstract persistence so the app uses a file and tests use memory.
public protocol PersistenceStore: Sendable {
    func load() -> PersistedState?
    func save(_ state: PersistedState)
}

/// JSON file store (Application Support by default).
public struct FilePersistenceStore: PersistenceStore {
    let url: URL

    public init(url: URL) { self.url = url }

    /// Default location: ~/Library/Application Support/NEEMA/state.json
    public static func defaultStore() -> FilePersistenceStore {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        let dir = base.appendingPathComponent("NEEMA", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return FilePersistenceStore(url: dir.appendingPathComponent("state.json"))
    }

    public func load() -> PersistedState? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(PersistedState.self, from: data)
    }

    public func save(_ state: PersistedState) {
        guard let data = try? JSONEncoder().encode(state) else { return }
        try? data.write(to: url, options: .atomic)
    }
}

/// In-memory store for tests / a simulated restart.
public final class InMemoryPersistenceStore: PersistenceStore, @unchecked Sendable {
    private let lock = NSLock()
    private var state: PersistedState?

    public init(_ initial: PersistedState? = nil) { self.state = initial }

    public func load() -> PersistedState? { lock.withLock { state } }
    public func save(_ state: PersistedState) { lock.withLock { self.state = state } }
}

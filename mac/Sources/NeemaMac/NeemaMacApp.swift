import Foundation
import SwiftUI
import NeemaKit

/// Entry point. Normally launches the SwiftUI dashboard; with `--headless` it
/// runs just the gRPC server + registry and narrates node-state changes to
/// stdout (used to prove the telemetry path end to end without a GUI).
@main
struct Entry {
    static let port = 50151
    static let joinToken = "dev-token"

    @MainActor
    static func main() async {
        if CommandLine.arguments.contains("--self-test") {
            exit(runSelfTests() ? 0 : 1)
        } else if CommandLine.arguments.contains("--headless") {
            await runHeadless()
        } else {
            NeemaMacApp.main()
        }
    }

    @MainActor
    static func runHeadless() async {
        // Unbuffer stdout so log lines appear immediately when piped/captured.
        setvbuf(stdout, nil, _IONBF, 0)
        let registry = NodeRegistry(staleAfter: 5, joinToken: joinToken)
        let bus = CommandBus()
        print("[mac] headless NeemaControl server on port \(port) — waiting for agents…")
        if CommandLine.arguments.contains("--demo-task") {
            Task { @MainActor in await runHeadlessDemoTask(registry: registry, bus: bus) }
        }
        do {
            try await ControlServer(registry: registry, bus: bus, port: port, joinToken: joinToken).run()
        } catch {
            print("[mac] server stopped: \(error)")
        }
    }
}

/// The SwiftUI master app. Hosts the gRPC server for its lifetime and renders
/// the live node dashboard.
struct NeemaMacApp: App {
    @State private var registry: NodeRegistry
    @State private var bus: CommandBus

    init() {
        let store = FilePersistenceStore.defaultStore()
        _registry = State(initialValue: NodeRegistry(staleAfter: 5, joinToken: Entry.joinToken, store: store))
        _bus = State(initialValue: CommandBus())
    }

    var body: some Scene {
        WindowGroup("NEEMA") {
            DashboardView(registry: registry, bus: bus,
                          macAddress: "http://127.0.0.1:\(Entry.port)", joinToken: Entry.joinToken)
                .task {
                    do {
                        try await ControlServer(
                            registry: registry, bus: bus, port: Entry.port, joinToken: Entry.joinToken
                        ).run()
                    } catch {
                        print("[mac] server stopped: \(error)")
                    }
                }
        }
    }
}

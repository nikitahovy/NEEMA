import Foundation

/// The Mac-side "Adopt device" flow. Given a reachable Windows host (OpenSSH
/// Server running) and admin credentials, it:
///   1. `scp`s the `neema-agent.exe` onto the host, then
///   2. `ssh`es in and runs a PowerShell bootstrap that installs the agent as an
///      auto-start, restart-on-failure Windows Service with the Mac's address +
///      join token baked in (the real service calls happen inside the agent's
///      `install` command, via the `windows-service` crate).
///
/// The command runner is injectable so the planned ssh/scp invocations and the
/// bootstrap script can be unit-tested without a live host.
public struct AdoptDevice {
    /// The Windows host to adopt.
    public struct Target: Sendable {
        public var host: String
        public var username: String
        public var identityFile: String?   // ssh private key; nil => agent/password
        public var port: Int

        public init(host: String, username: String, identityFile: String? = nil, port: Int = 22) {
            self.host = host
            self.username = username
            self.identityFile = identityFile
            self.port = port
        }
    }

    /// What to install and how the node phones home.
    public struct Plan: Sendable {
        public var macAddress: String       // e.g. "http://192.168.1.10:50151"
        public var joinToken: String
        public var localAgentExe: String    // path to neema-agent.exe on the Mac
        public var remoteTempPath: String   // upload landing spot
        public var installDir: String       // final install directory
        public var serviceName: String

        public init(
            macAddress: String,
            joinToken: String,
            localAgentExe: String,
            remoteTempPath: String = #"C:/Windows/Temp/neema-agent.exe"#,
            installDir: String = #"C:\Program Files\NEEMA"#,
            serviceName: String = "NeemaAgent"
        ) {
            self.macAddress = macAddress
            self.joinToken = joinToken
            self.localAgentExe = localAgentExe
            self.remoteTempPath = remoteTempPath
            self.installDir = installDir
            self.serviceName = serviceName
        }

        var remoteExePath: String { #"\#(installDir)\neema-agent.exe"# }
    }

    public struct Command: Equatable, Sendable {
        public let tool: String
        public let arguments: [String]
    }

    public struct CommandResult: Sendable {
        public let exitCode: Int32
        public let stdout: String
        public let stderr: String
        public init(exitCode: Int32, stdout: String = "", stderr: String = "") {
            self.exitCode = exitCode
            self.stdout = stdout
            self.stderr = stderr
        }
    }

    public enum AdoptError: Error, CustomStringConvertible {
        case missingLocalBinary(String)
        case commandFailed(Command, CommandResult)

        public var description: String {
            switch self {
            case .missingLocalBinary(let path):
                return "agent binary not found at \(path)"
            case .commandFailed(let cmd, let result):
                return "\(cmd.tool) failed (exit \(result.exitCode)): \(result.stderr)"
            }
        }
    }

    public typealias Runner = @Sendable (Command) throws -> CommandResult

    let runner: Runner

    public init(runner: @escaping Runner = AdoptDevice.processRunner) {
        self.runner = runner
    }

    /// The ordered commands the flow will execute: upload, then bootstrap.
    public func plannedCommands(target: Target, plan: Plan) -> [Command] {
        [uploadCommand(target: target, plan: plan),
         bootstrapCommand(target: target, plan: plan)]
    }

    /// Execute the adopt flow, failing fast on the first non-zero exit.
    public func adopt(target: Target, plan: Plan) throws {
        for command in plannedCommands(target: target, plan: plan) {
            let result = try runner(command)
            guard result.exitCode == 0 else {
                throw AdoptError.commandFailed(command, result)
            }
        }
    }

    // MARK: - Command construction

    func uploadCommand(target: Target, plan: Plan) -> Command {
        var args: [String] = ["-P", String(target.port), "-o", "StrictHostKeyChecking=accept-new"]
        if let key = target.identityFile { args += ["-i", key] }
        args += [plan.localAgentExe, "\(target.username)@\(target.host):\(plan.remoteTempPath)"]
        return Command(tool: "scp", arguments: args)
    }

    func bootstrapCommand(target: Target, plan: Plan) -> Command {
        let script = Self.bootstrapScript(plan: plan)
        var args: [String] = ["-p", String(target.port), "-o", "StrictHostKeyChecking=accept-new"]
        if let key = target.identityFile { args += ["-i", key] }
        args += [
            "\(target.username)@\(target.host)",
            "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-EncodedCommand", Self.encodePowerShell(script),
        ]
        return Command(tool: "ssh", arguments: args)
    }

    /// The PowerShell bootstrap executed on the Windows host. It calls the agent's
    /// own `install` command, which performs the real Windows Service registration
    /// (auto-start + restart-on-failure) via the `windows-service` crate.
    public static func bootstrapScript(plan: Plan) -> String {
        """
        $ErrorActionPreference = 'Stop'
        $installDir = '\(plan.installDir)'
        New-Item -ItemType Directory -Force -Path $installDir | Out-Null
        Move-Item -Force '\(plan.remoteTempPath)' '\(plan.remoteExePath)'
        # Idempotent re-adopt: remove any prior service first (ignore if absent).
        & '\(plan.remoteExePath)' uninstall 2>$null
        # Install as an auto-start service with restart-on-failure, baking in the
        # Mac address + join token so the node reconnects on every boot.
        & '\(plan.remoteExePath)' install --server '\(plan.macAddress)' --token '\(plan.joinToken)'
        Write-Host 'NEEMA agent installed as service \(plan.serviceName) and started.'
        """
    }

    /// PowerShell `-EncodedCommand` expects base64 of the UTF-16LE script bytes.
    public static func encodePowerShell(_ script: String) -> String {
        let data = Data(script.utf16.flatMap { [UInt8($0 & 0xff), UInt8($0 >> 8)] })
        return data.base64EncodedString()
    }

    // MARK: - Default runner (real ssh/scp via Process)

    @Sendable
    public static func processRunner(_ command: Command) throws -> CommandResult {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [command.tool] + command.arguments

        let out = Pipe(), err = Pipe()
        process.standardOutput = out
        process.standardError = err
        try process.run()
        let outData = out.fileHandleForReading.readDataToEndOfFile()
        let errData = err.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()

        return CommandResult(
            exitCode: process.terminationStatus,
            stdout: String(decoding: outData, as: UTF8.self),
            stderr: String(decoding: errData, as: UTF8.self)
        )
    }
}

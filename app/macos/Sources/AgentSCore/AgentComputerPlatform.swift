import Foundation

/// The computer running the work, independent of where the agent's model runs.
public enum AgentComputerPlatform: Hashable, Sendable {
    case macOS
    case windows
    case linux
    case cloud

    public init(location: AgentLocation, cloudComputer: CloudComputer?, reportedOS: String? = nil) {
        switch location {
        case .thisMac:
            self = .macOS
        case .linuxVM:
            self = .linux
        case .cloud:
            if cloudComputer == .box {
                self = .linux
            } else {
                switch reportedOS?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
                case "macos", "mac", "darwin": self = .macOS
                case "windows", "win32": self = .windows
                case "linux": self = .linux
                default: self = .cloud
                }
            }
        }
    }

    public var label: String {
        switch self {
        case .macOS: "macOS"
        case .windows: "Windows"
        case .linux: "Linux"
        case .cloud: AgentLocation.cloud.displayName
        }
    }
}

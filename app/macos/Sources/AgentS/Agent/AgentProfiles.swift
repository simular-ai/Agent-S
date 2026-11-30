import Foundation
import AgentSCore

/// What an agent's settings already say about it. Every profile line starts here, so a group member
/// has a profile the moment it joins — no blank rows, and nothing typed twice.
enum AgentProfiles {
    static func defaults(for config: AgentConfig) -> AgentProfileDefaults {
        AgentProfileDefaults(canDo: canDo(config), goodAt: goodAt(config), canAccess: canAccess(config))
    }

    /// The resolved profile for a group member, with the role it was given in that group.
    static func summary(for config: AgentConfig, groupRole: String? = nil,
                        handle: String? = nil) -> AgentProfileSummary {
        AgentProfileSummary(profile: config.profile, defaults: defaults(for: config),
                            groupRole: groupRole, handle: handle)
    }

    private static func canDo(_ config: AgentConfig) -> [String] {
        var canDo = [config.harness.displayName, "runs on \(config.taskComputerName)"]
        switch config.harness {
        case .codex, .claudeCode:
            canDo.append("edits files and runs shell commands")
            if config.codexWorkspaceURL != nil { canDo.append("works in its own folder") }
        case .deepSeek:
            canDo.append("reads and writes files and runs shell commands")
        case .sai:
            canDo.append("uses websites and apps on a cloud computer")
        }
        return canDo
    }

    private static func goodAt(_ config: AgentConfig) -> [String] {
        switch config.harness {
        case .codex, .claudeCode: ["code", "repositories", "debugging", "shell commands"]
        case .deepSeek: ["analysis", "reasoning", "research"]
        case .sai: ["websites", "browsing", "computer use"]
        }
    }

    /// Only what the settings actually grant: the computer, the Codex access mode, the folder, and
    /// whether the model runs here or is hosted.
    private static func canAccess(_ config: AgentConfig) -> [String] {
        var access: [String] = []
        switch config.privacy.location {
        case .thisMac: access.append("apps, files and the screen on This Mac")
        case .linuxVM: access.append("an isolated sandbox on This Mac, not your own files")
        case .cloud: access.append("a private cloud computer (\(config.computer == .sai ? "Sai" : "Simular Box"))")
        }
        if let mode = config.localCodexSandboxMode {
            access.append(mode == .fullAccess ? "full access to This Mac" : "the Codex sandbox only")
        }
        if let folder = config.codexWorkspaceURL {
            access.append("the folder \(folder.path)")
        }
        access.append(config.provider == .ollama ? "a model that runs on this Mac" : "a hosted model, so requests leave the Mac")
        return access
    }
}

extension AgentConfig {
    /// The profile as the user wrote it, with the derived lines as the fallback.
    var profileSummary: AgentProfileSummary {
        AgentProfiles.summary(for: self)
    }
}

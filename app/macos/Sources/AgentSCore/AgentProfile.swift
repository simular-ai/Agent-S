import Foundation

/// What an agent can do, shared by its profile and group responder selection.
///
/// Every field is optional and older agents have none: a field the user never filled in falls back to
/// what the agent's settings already prove (its harness, its computer, its access), so no agent ever
/// shows a blank profile.
public struct AgentProfile: Codable, Equatable, Sendable {
    /// What the agent can do, e.g. "edit files, run shell commands, review a diff".
    public var canDo: String?
    /// What the agent is good at, e.g. "debugging Swift, backend APIs".
    public var goodAt: String?
    /// What the agent can reach, e.g. "This Mac, ~/Workspace/Agent-S, full access".
    public var canAccess: String?
    /// User-supplied benchmark results and their sources for this agent's configuration.
    public var benchmarks: String?

    public init(canDo: String? = nil, goodAt: String? = nil, canAccess: String? = nil, benchmarks: String? = nil) {
        self.canDo = canDo
        self.goodAt = goodAt
        self.canAccess = canAccess
        self.benchmarks = benchmarks
    }

    public var isEmpty: Bool {
        Self.items(canDo).isEmpty && Self.items(goodAt).isEmpty && Self.items(canAccess).isEmpty
            && Self.trimmed(benchmarks) == nil
    }

    /// A profile with nothing written in it is stored as no profile at all, so the derived lines show.
    public var normalized: AgentProfile? {
        isEmpty ? nil : AgentProfile(canDo: Self.joined(canDo), goodAt: Self.joined(goodAt),
                                     canAccess: Self.joined(canAccess), benchmarks: Self.trimmed(benchmarks))
    }

    fileprivate static func trimmed(_ text: String?) -> String? {
        guard let text = text?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty else { return nil }
        return text
    }

    /// Free text is split the way people write lists: one item per line, or comma/semicolon separated.
    public static func items(_ text: String?) -> [String] {
        guard let text else { return [] }
        var seen = Set<String>()
        return text.split(whereSeparator: { $0 == "\n" || $0 == "," || $0 == ";" })
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .filter { seen.insert($0.lowercased()).inserted }
    }

    private static func joined(_ text: String?) -> String? {
        let items = items(text)
        return items.isEmpty ? nil : items.joined(separator: ", ")
    }
}

/// What an agent's settings prove about it before the user writes anything in its profile.
public struct AgentProfileDefaults: Equatable, Sendable {
    public var canDo: [String]
    public var goodAt: [String]
    public var canAccess: [String]

    public init(canDo: [String] = [], goodAt: [String] = [], canAccess: [String] = []) {
        self.canDo = canDo
        self.goodAt = goodAt
        self.canAccess = canAccess
    }
}

/// One agent's profile, resolved: what the profile button opens, and what the responder picker
/// reads before it assigns a request. The user's own words win; anything left blank comes from the
/// agent's settings; anything that is still blank says so, rather than rendering an empty row.
public struct AgentProfileSummary: Equatable, Sendable {
    public let canDo: [String]
    public let goodAt: [String]
    public let canAccess: [String]
    public let benchmarks: String?
    /// This member's job in **this** group chat, as written by the user (or a sensible default).
    public let groupRole: [String]
    /// True when the user wrote the group role themselves rather than getting the default.
    public let hasWrittenGroupRole: Bool

    public init(profile: AgentProfile? = nil, defaults: AgentProfileDefaults = .init(),
                groupRole: String? = nil, handle: String? = nil) {
        canDo = Self.resolve(profile?.canDo, defaults.canDo)
        goodAt = Self.resolve(profile?.goodAt, defaults.goodAt)
        canAccess = Self.resolve(profile?.canAccess, defaults.canAccess)
        benchmarks = AgentProfile.trimmed(profile?.benchmarks)
        let written = AgentProfile.items(groupRole)
        hasWrittenGroupRole = !written.isEmpty
        var mention = "its handle"
        if let handle {
            let trimmed = handle.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { mention = "@" + trimmed }
        }
        self.groupRole = written.isEmpty ? [Self.defaultRole(mention: mention)] : written
    }

    /// A member that has no written role still has one: take the request that matches its skills.
    public static func defaultRole(mention: String) -> String {
        "general member: takes a request that matches its skills, or a request for \(mention)"
    }

    /// One paragraph for the member's own turn prompt.
    public var promptText: String {
        "can do: \(canDo.joined(separator: ", ")); good at: \(goodAt.joined(separator: ", ")); "
            + "can access: \(canAccess.joined(separator: ", ")); role in this group: "
            + groupRole.joined(separator: ", ") + (benchmarks.map { "; benchmarks: " + $0 } ?? "")
    }

    private static func resolve(_ written: String?, _ fallback: [String]) -> [String] {
        let written = AgentProfile.items(written)
        if !written.isEmpty { return written }
        return fallback.isEmpty ? ["not described yet"] : fallback
    }
}

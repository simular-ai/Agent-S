import Foundation

/// One turn, captured as evidence. Append-only; the raw record is the only thing the miner reads.
public struct Episode: Equatable, Codable, Identifiable, Sendable {
    public enum Outcome: String, Codable, Sendable {
        /// A check outside the agent confirmed the effect (test, diff, page state, or the user).
        case verifiedSuccess
        case failed
        /// The turn ended, but nothing independently confirmed the result.
        case unverified
    }

    public struct Step: Equatable, Codable, Sendable {
        public let tool: String
        public let summary: String

        public init(tool: String, summary: String) {
            self.tool = String(tool.prefix(64))
            self.summary = String(summary.prefix(Episode.maxStepBytes))
        }
    }

    public static let maxTaskBytes = 2_048
    public static let maxStepBytes = 256
    public static let maxSteps = 80

    public let id: UUID
    public let task: String
    public let outcome: Outcome
    public let steps: [Step]
    public let routeKey: String
    public let fingerprint: String
    public let startedAt: Date
    public let durationMS: Int

    public init(id: UUID = UUID(), task: String, outcome: Outcome, steps: [Step],
                routeKey: String, fingerprint: String, startedAt: Date = .now, durationMS: Int = 0) {
        self.id = id
        self.task = String(task.prefix(Self.maxTaskBytes))
        self.outcome = outcome
        self.steps = Array(steps.prefix(Self.maxSteps))
        self.routeKey = routeKey
        self.fingerprint = fingerprint
        self.startedAt = startedAt
        self.durationMS = max(0, durationMS)
    }

    /// Redact before anything touches disk. Keys and tokens never reach the episode log.
    public func redacted() -> Episode {
        Episode(id: id, task: EpisodeRedaction.redact(task), outcome: outcome,
                steps: steps.map { Step(tool: $0.tool, summary: EpisodeRedaction.redact($0.summary)) },
                routeKey: routeKey, fingerprint: fingerprint, startedAt: startedAt, durationMS: durationMS)
    }
}

/// Small, deterministic redactor. Not a compliance tool: it removes the shapes that leak most often.
public enum EpisodeRedaction {
    private static let patterns: [(String, String)] = [
        (#"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{12,}"#, "$1[redacted]"),
        (#"(?i)\b(sk-[A-Za-z0-9_-]{8,})"#, "[redacted-key]"),
        (#"(?i)\b(gh[pousr]_[A-Za-z0-9]{16,})"#, "[redacted-token]"),
        (#"(?i)\b(xox[baprs]-[A-Za-z0-9-]{8,})"#, "[redacted-token]"),
        (#"(?i)((?:password|passwd|passphrase|secret|api[_-]?key|access[_-]?token|refresh[_-]?token)\s*[=:]\s*)\S+"#, "$1[redacted]"),
        (#"\b[A-Fa-f0-9]{32,}\b"#, "[redacted-hex]"),
        (#"\b[A-Za-z0-9+/]{40,}={0,2}\b"#, "[redacted-blob]"),
    ]

    public static func redact(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        var result = text
        for (pattern, template) in patterns {
            guard let expression = try? NSRegularExpression(pattern: pattern) else { continue }
            let range = NSRange(result.startIndex..., in: result)
            result = expression.stringByReplacingMatches(in: result, range: range, withTemplate: template)
        }
        return result
    }
}

/// Deterministic miner. It clusters verified episodes and records *hints*: it never invents a contract,
/// so it never produces something the app would run without re-deriving.
public enum ProcedureMiner {
    public static let minimumVerifiedSuccesses = 3
    public static let minimumSteps = 2
    public static let minimumTerms = 2
    public static let maximumHints = 8
    public static let maximumTerms = 8

    private static let stopwords: Set<Substring> = [
        "the", "and", "for", "with", "that", "this", "from", "into", "then", "than", "have", "your", "you",
        "all", "any", "can", "use", "using", "make", "just", "but", "not", "are", "was", "our", "out", "get",
        "how", "what", "when", "which", "will", "should", "about", "after", "before", "them", "they", "there",
        "here", "its", "please", "need", "want", "could", "would", "does", "did", "now", "new", "one", "two",
    ]

    /// Stable across runs: the meaningful words of the task plus the tool sequence it used.
    public static func signature(for episode: Episode) -> String? {
        let terms = Self.terms(episode.task)
        guard terms.count >= minimumTerms, episode.steps.count >= minimumSteps else { return nil }
        let tools = episode.steps.prefix(12).map { $0.tool.lowercased() }.joined(separator: "+")
        return (terms + ["|", tools]).joined(separator: " ")
    }

    public static func mine(_ episodes: [Episode], existing: ProcedureLibrary,
                            limit: Int = ProcedureMiner.maximumHints) -> [ProcedureHint] {
        var clusters: [String: [Episode]] = [:]
        for episode in episodes {
            guard let signature = signature(for: episode) else { continue }
            clusters[signature, default: []].append(episode)
        }
        var hints: [ProcedureHint] = []
        for (signature, cluster) in clusters {
            guard existing.hint(signature: signature) == nil else { continue }
            let successes = cluster.filter { $0.outcome == .verifiedSuccess }
                .sorted { $0.startedAt > $1.startedAt }
            guard successes.count >= minimumVerifiedSuccesses, let latest = successes.first else { continue }
            let tools = latest.steps.map { $0.tool }
            let matching = successes.filter { $0.steps.map { $0.tool } == tools }
            guard matching.count >= minimumVerifiedSuccesses else { continue }
            let fingerprint = dominantFingerprint(matching)
            let intent = latest.task.split(whereSeparator: \.isNewline)
                .first(where: { !$0.allSatisfy(\.isWhitespace) })
                .map { String($0).trimmingCharacters(in: .whitespaces) } ?? latest.task
            guard let hint = try? ProcedureHint(signature: signature, intent: intent,
                                                steps: latest.steps.map { ProcedureHint.Step(tool: $0.tool, summary: $0.summary) },
                                                verifiedSuccesses: matching.count, attempts: cluster.count,
                                                episodeIDs: matching.prefix(ProcedureHint.maxEpisodeIDs).map(\.id),
                                                fingerprint: fingerprint) else { continue }
            hints.append(hint)
        }
        return Array(hints.sorted {
            if $0.verifiedSuccesses != $1.verifiedSuccesses { return $0.verifiedSuccesses > $1.verifiedSuccesses }
            return $0.signature < $1.signature
        }.prefix(limit))
    }

    private static func terms(_ task: String) -> [String] {
        let words = task.lowercased().split { !$0.isLetter && !$0.isNumber }
        var seen: Set<Substring> = []
        var terms: [Substring] = []
        for word in words where word.count >= 3 && !stopwords.contains(word) && !seen.contains(word) {
            seen.insert(word)
            terms.append(word)
            if terms.count == maximumTerms { break }
        }
        return terms.sorted().map(String.init)
    }

    private static func dominantFingerprint(_ episodes: [Episode]) -> String {
        var counts: [String: Int] = [:]
        for episode in episodes { counts[episode.fingerprint, default: 0] += 1 }
        return counts.sorted {
            if $0.value != $1.value { return $0.value > $1.value }
            return $0.key < $1.key
        }.first?.key ?? ""
    }
}

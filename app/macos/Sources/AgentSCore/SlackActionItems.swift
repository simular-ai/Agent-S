import Foundation

enum SlackActionItems {
    static var mention: Regex<(Substring, Substring)> {
        #/<@([A-Z0-9]+)(?:\|[^>]+)?>/#
    }

    static func title(for message: SlackMessage, addressedTo user: String) -> String? {
        guard !message.isBot, let sender = message.user, sender != user, message.text.contains("<@") else { return nil }

        let mention = Self.mention
        let link = #/<https?:\/\/[^>]+>/#
        let request = #/
            (?i)^
            (?:(?:can|could|would|will)\s+you\s+)?
            (?:please\s+)?
            ((?:review|check|confirm|send|share|update|fix|approve|read|reply|look|take|test|
                verify|provide|schedule|draft|add|help|let|make|book|investigate|write|run|
                submit|finish|prepare|give|respond|forward|resolve|upload|set\s+up|
                follow\s+up|sign\s+off)\b(?:\s+.+)?)
            [.?]?$
            /#
        let question = #/(?i)^(?:what|which|when|where|who|why|how|do|did|have|are|is)\b.+\?$/#
        let revisedArtifact = #/
            (?i)^(?:i(?:['’]ve|\s+have)\s+)?(?:revised|updated|attached|shared)\s+
            (.{0,80}?\b(?:wireframe|design|mockup|draft|proposal|document|spec|prototype|deck|plan)\b)
            /#

        let lines = requestLines(in: message.text)
        let hasRecipientLine = lines.contains { line in
            line.matches(of: mention).contains { $0.1 == user }
                && line.replacing(mention, with: "").trimmingCharacters(in: .whitespaces).isEmpty
        }
        let hasArtifactLink = lines.contains { $0.firstMatch(of: link) != nil }

        let sentences = lines.flatMap {
            $0.replacingOccurrences(of: #"([.!?])\s+(?=[^<\s]|<@[^>]+>\s*\p{L})"#, with: "$1\n", options: .regularExpression)
                .split(whereSeparator: \.isNewline)
        }
        for sentence in sentences {
            let recipients = sentence.matches(of: mention).map(\.1)
            guard recipients.contains(Substring(user)) || (recipients.isEmpty && hasRecipientLine) else { continue }
            let plain = sentence.replacing(mention, with: "")
                .replacing(link) { match in
                    match.output.dropLast().split(separator: "|", maxSplits: 1).dropFirst().first.map(String.init) ?? "the link"
                }
                .replacingOccurrences(of: #"(?i)^\s*(?:hi|hey|hello)\s*[,!:]\s*"#,
                                      with: "", options: .regularExpression)
                .trimmingCharacters(in: .whitespaces.union(CharacterSet(charactersIn: ",:!*")))
            if let request = plain.firstMatch(of: request) {
                return displayTitle(request.1.trimmingCharacters(in: CharacterSet(charactersIn: ".?")))
            }
            if plain.wholeMatch(of: question) != nil {
                return displayTitle("Answer: " + plain)
            }
            if hasArtifactLink, let artifact = plain.firstMatch(of: revisedArtifact) {
                return displayTitle("Review " + artifact.1)
            }
        }
        return nil
    }

    static func requestLines(in text: String) -> [String] {
        // Remove code and Slack block quotes before checking for addresses or requests.
        let content = text.replacingOccurrences(of: #"(?s)```.*?(?:```|$)"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: #"`[^`\n]*`"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: #"(?m)^[ \t]*(?:>>>|&gt;&gt;&gt;)[\s\S]*"#, with: "", options: .regularExpression)
        return content.split(whereSeparator: \.isNewline).map {
            $0.trimmingCharacters(in: .whitespaces)
        }.filter { !$0.hasPrefix(">") && !$0.hasPrefix("&gt;") }
    }

    private static func displayTitle(_ text: some StringProtocol) -> String {
        let words = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let title = words.prefix(96)
        return title.prefix(1).uppercased() + title.dropFirst() + (words.count > title.count ? "…" : "")
    }
}

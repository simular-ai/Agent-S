import Foundation

extension ActionItem {
    public enum Priority: Int, Sendable {
        case high, medium, low
    }

    public var newestMessageDate: Date? {
        sources.compactMap(\.messageDate).max()
    }

    public func priority(as identity: SlackIdentity? = nil, at now: Date) -> Priority {
        let priorities = sources.map { source -> Priority in
            if let date = source.messageDate, now >= Self.outdatedAt(date) { return .low }

            let quote = source.service == "Gmail" ? title + "\n" + source.quote : source.quote
            let text = SlackActionItems.requestLines(in: quote).joined(separator: " ")
            if source.service == "Slack",
               let recipient = slackThread?.user ?? matchingUser(for: source, as: identity),
               text.matches(of: SlackActionItems.mention).contains(where: { $0.1 == recipient }) {
                return .high
            }

            let plain = text.replacing(#/<[^>]*>|https?:\/\/\S+/#, with: " ")
                .trimmingCharacters(in: .whitespaces)
            if plain.contains(#/(?i)\b(?:urgent(?:ly)?|asap|block(?:er|ing)|by\s+(?:today|tomorrow)|(?:due|needed)\s+(?:today|tomorrow))\b/#) {
                return .high
            }
            let broadcast = source.service == "Slack" && text.contains(#/<!\b(?:channel|here|everyone)(?:\|[^>]+)?>/#)
            if !broadcast, plain.contains(#/(?i)\b(?:need (?:your )?review|please take a look)\b/#) {
                return .high
            }
            if plain.contains(#/(?i)\b(?:can you|could you|would you|please|needs? (?:review|approval|help))\b/#)
                || plain.contains(#/(?i)^(?:review|check|approve|help|confirm)\b/#)
                || plain.hasSuffix("?")
                || due?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false {
                return .medium
            }
            return .low
        }
        return priorities.min { $0.rawValue < $1.rawValue } ?? .low
    }

    private func matchingUser(for source: Source, as identity: SlackIdentity?) -> String? {
        let workspace = URLComponents(url: source.url, resolvingAgainstBaseURL: false)?
            .queryItems?.first { $0.name == "team" }?.value
        return workspace == nil || workspace == identity?.teamID ? identity?.userID : nil
    }

    public static func outdatedAt(_ date: Date) -> Date {
        date.addingTimeInterval(7 * 24 * 60 * 60)
    }

    public static func ranked<Value>(
        _ values: [Value], item: (Value) -> Self, as identity: SlackIdentity? = nil, at now: Date
    ) -> [(value: Value, priority: Priority)] {
        values.map { value in
            let actionItem = item(value)
            return (value: value, priority: actionItem.priority(as: identity, at: now),
                    date: actionItem.newestMessageDate ?? .distantPast)
        }.sorted {
            if $0.priority != $1.priority { return $0.priority.rawValue < $1.priority.rawValue }
            return $0.date > $1.date
        }.map { ($0.value, $0.priority) }
    }
}

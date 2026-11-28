import Foundation

public struct TaskChatMember: Identifiable, Equatable, Codable, Sendable {
    public let id: UUID
    public let name: String
    public let handle: String

    public init(id: UUID, name: String, handle: String) {
        self.id = id
        self.name = name
        self.handle = handle
    }
}

public struct TaskChatMessage: Identifiable, Equatable, Codable, Sendable {
    public enum Author: Equatable, Codable, Sendable {
        case user
        case bot(id: UUID, name: String, avatarColor: Int?, avatarImage: String?)
        case notice
    }

    public let id: UUID
    public let author: Author
    public let text: String

    public init(id: UUID = UUID(), author: Author, text: String) {
        self.id = id
        self.author = author
        self.text = text
    }
}

public enum TaskChatRouting {
    private static let locale = Locale(identifier: "en_US_POSIX")
    private static let slugSeparators = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyz0123456789").inverted
    private static let mentionStart = try! NSRegularExpression(pattern: #"(?<![\p{L}\p{N}\p{M}_@./=\\])@(?=[\p{L}\p{N}\p{M}_-])"#)
    private static let inlineCode = #"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)"#

    public static func members(for bots: [(id: UUID, name: String)], retaining existing: [TaskChatMember] = [],
                               reservedHandles: Set<String> = []) -> [TaskChatMember] {
        var ids = Set<UUID>()
        var handles = reservedHandles.union(existing.map(\.handle))
        var members: [TaskChatMember] = []
        for bot in bots where ids.insert(bot.id).inserted {
            if let match = existing.first(where: { $0.id == bot.id }) {
                members.append(TaskChatMember(id: bot.id, name: bot.name, handle: match.handle))
                continue
            }
            let words = bot.name.folding(options: [.diacriticInsensitive, .widthInsensitive], locale: locale)
                .lowercased().components(separatedBy: slugSeparators).filter { !$0.isEmpty }
            let base = words.isEmpty ? "bot" : words.joined(separator: "-")
            var handle = base
            var suffix = 2
            while !handles.insert(handle).inserted {
                handle = "\(base)-\(suffix)"
                suffix += 1
            }
            members.append(TaskChatMember(id: bot.id, name: bot.name, handle: handle))
        }
        return members
    }

    /// Nil means an explicit mention could not be resolved. An unaddressed message goes to the roster.
    public static func userRecipients(in text: String, members: [TaskChatMember], reservedHandles: Set<String> = []) -> [UUID]? {
        let handles = aliases(for: members, using: \.handle)
        let names = aliases(for: members, using: \.name).filter { !reservedHandles.contains($0.key) }
        // Handles remain authoritative when somebody's display name is spelled the same way.
        let targets = handles.merging(names) { handle, _ in handle }
        let tokens = targets.keys.sorted { $0.count > $1.count }
        var recipients: [UUID] = []
        var addressed = false
        for line in routableLines(in: text) {
            let literal = String(line).replacingOccurrences(of: inlineCode, with: " ", options: .regularExpression)
            let matches = mentionStart.matches(in: literal, range: NSRange(literal.startIndex..., in: literal))
            for match in matches {
                guard let start = Range(match.range, in: literal) else { continue }
                addressed = true
                let tail = literal[start.upperBound...]
                guard let token = tokens.first(where: { matchesMention($0, in: tail) }),
                      let ids = targets[token], ids.count == 1, let id = ids.first else { return nil }
                recipients.append(id)
            }
        }
        return nextRecipients(addressed ? recipients : members.map(\.id), members: members, excluding: [])
    }

    /// A bot addresses another bot with a standalone, nonempty @handle: request line.
    public static func botRecipients(in text: String, members: [TaskChatMember]) -> [UUID] {
        let handles = aliases(for: members, using: \.handle)
        let recipients = routableLines(in: text).compactMap { line -> UUID? in
            guard line.first == "@", let separator = line.firstIndex(of: ":") else { return nil }
            let handle = folded(String(line[line.index(after: line.startIndex)..<separator]))
            let request = line[line.index(after: separator)...]
            guard request.contains(where: { !$0.isWhitespace }),
                  let ids = handles[handle], ids.count == 1 else { return nil }
            return ids.first
        }
        return nextRecipients(recipients, members: members, excluding: [])
    }

    /// Keep order and schedule each member at most once for the current user message.
    public static func nextRecipients(_ candidates: [UUID], members: [TaskChatMember], excluding scheduled: Set<UUID>) -> [UUID] {
        let membership = Set(members.map(\.id))
        var seen = scheduled
        return candidates.filter { membership.contains($0) && seen.insert($0).inserted }
    }

    private static func aliases(for members: [TaskChatMember], using key: KeyPath<TaskChatMember, String>) -> [String: Set<UUID>] {
        var aliases: [String: Set<UUID>] = [:]
        for member in members {
            let alias = folded(member[keyPath: key])
            if !alias.isEmpty { aliases[alias, default: []].insert(member.id) }
        }
        return aliases
    }

    private static func folded(_ value: String) -> String {
        value.trimmingCharacters(in: .whitespacesAndNewlines).folding(options: .caseInsensitive, locale: locale)
    }

    private static func matchesMention(_ token: String, in tail: Substring) -> Bool {
        guard let range = tail.range(of: token, options: [.anchored, .caseInsensitive], locale: locale) else { return false }
        guard range.upperBound < tail.endIndex else { return true }
        let next = tail[range.upperBound]
        return !next.isLetter && !next.isNumber && next != "_" && next != "-" && next != "@"
    }

    /// Explicit directives in Markdown block quotes, fenced code, and indented code are examples.
    private static func routableLines(in text: String) -> [Substring] {
        var fence: (marker: Character, width: Int)?
        var lines: [Substring] = []
        for line in text.split(whereSeparator: \.isNewline) {
            let indent = line.prefix(while: { $0 == " " || $0 == "\t" })
            let content = line.dropFirst(indent.count)
            if let marker = content.first, marker == "`" || marker == "~" {
                let width = content.prefix(while: { $0 == marker }).count
                if width >= 3 {
                    if let current = fence {
                        if current.marker == marker, width >= current.width, content.dropFirst(width).allSatisfy(\.isWhitespace) {
                            fence = nil
                        }
                    } else if indent.count <= 3, !indent.contains("\t") {
                        fence = (marker, width)
                    }
                }
            }
            if fence == nil, indent.count <= 3, !indent.contains("\t"), !content.hasPrefix(">") {
                lines.append(content)
            }
        }
        return lines
    }
}

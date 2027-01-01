import Foundation
#if canImport(UniformTypeIdentifiers)
import UniformTypeIdentifiers
#endif

public struct TaskChatMember: Identifiable, Equatable, Codable, Sendable {
    public let id: UUID
    public let name: String
    public let handle: String
    /// What this agent does in **this** group chat, written by the user: the task it takes by default,
    /// what it owns, who it hands work to. Fed to the responder picker and to the member's own turn.
    public var groupRole: String?

    public init(id: UUID, name: String, handle: String, groupRole: String? = nil) {
        self.id = id
        self.name = name
        self.handle = handle
        self.groupRole = groupRole
    }
}

public struct TaskChatMessage: Identifiable, Equatable, Codable, Sendable {
    public enum Author: Equatable, Codable, Sendable {
        case user
        case bot(id: UUID, name: String, avatarColor: Int?, avatarImage: String?, harness: Harness? = nil)
        case notice
    }

    public let id: UUID
    public let author: Author
    public let text: String
    public let sentAt: Date?
    public let needsOpenRouterKey: Bool?
    public let sandboxWasOff: Bool?
    public let isPartialReply: Bool?
    public let wasStopped: Bool?
    /// Whether this user message was delivered into an active turn.
    public var isSteering: Bool?
    public let attachmentNames: [String]?
    public let attachmentPreviews: [Data?]?
    /// The user request a bot's reply answers. Set on bot replies.
    public let originalUserMessageID: UUID?
    /// The dispatch that produced this reply, which can differ from its quote after a continuation.
    public let requestMessageID: UUID?
    public let attachmentBatchID: UUID?
    /// The message the user picked to reply to. Set on messages the user sends as a reply.
    public let replyToMessageID: UUID?
    /// The attachment message this message is about, resolved when the user sent it. Stored so a
    /// reply that starts later — after a handoff, or after newer uploads — cannot resolve to a
    /// different set of files than the one the user meant.
    public var attachmentSourceMessageID: UUID?
    // Older transcripts are already ordered in storage and have no sequence numbers.
    private let transcriptOrder: Int?

    public var orderInTranscript: Int { transcriptOrder ?? 0 }

    public var agentAuthorID: UUID? {
        guard case let .bot(id, _, _, _, _) = author else { return nil }
        return id
    }

    public init(id: UUID = UUID(), author: Author, text: String, attachmentNames: [String]? = nil,
                attachmentPreviews: [Data?]? = nil, originalUserMessageID: UUID? = nil,
                replyToMessageID: UUID? = nil, requestMessageID: UUID? = nil, attachmentBatchID: UUID? = nil,
                attachmentSourceMessageID: UUID? = nil, transcriptOrder: Int? = nil,
                needsOpenRouterKey: Bool? = nil, isPartialReply: Bool? = nil, isSteering: Bool? = nil,
                wasStopped: Bool? = nil, sandboxWasOff: Bool? = nil, sentAt: Date? = nil) {
        self.id = id
        self.author = author
        self.text = text
        self.sentAt = sentAt
        self.needsOpenRouterKey = needsOpenRouterKey
        self.sandboxWasOff = sandboxWasOff
        self.isPartialReply = isPartialReply
        self.wasStopped = wasStopped
        self.isSteering = isSteering
        self.attachmentNames = attachmentNames
        self.attachmentPreviews = attachmentPreviews
        self.originalUserMessageID = originalUserMessageID
        self.requestMessageID = requestMessageID
        self.attachmentBatchID = attachmentBatchID
        self.attachmentSourceMessageID = attachmentSourceMessageID
        self.replyToMessageID = replyToMessageID
        self.transcriptOrder = transcriptOrder
    }

    /// A copy carrying an explicit position. Transcripts written before sequence numbers existed
    /// are only in array order, so they need one assigned once instead of sorting on equal keys.
    public func numbered(_ order: Int) -> TaskChatMessage {
        TaskChatMessage(id: id, author: author, text: text, attachmentNames: attachmentNames,
                        attachmentPreviews: attachmentPreviews, originalUserMessageID: originalUserMessageID,
                        replyToMessageID: replyToMessageID, requestMessageID: requestMessageID,
                        attachmentBatchID: attachmentBatchID,
                        attachmentSourceMessageID: attachmentSourceMessageID, transcriptOrder: order,
                        needsOpenRouterKey: needsOpenRouterKey, isPartialReply: isPartialReply,
                        isSteering: isSteering, wasStopped: wasStopped, sandboxWasOff: sandboxWasOff, sentAt: sentAt)
    }

    /// Number messages in the order the transcript already stores them. Their visible order is what
    /// the user has been reading, so it is preserved exactly; only the missing keys are filled in.
    public static func numberingInStoredOrder(_ messages: [TaskChatMessage], startingAt start: Int = 1)
        -> [TaskChatMessage] {
        messages.enumerated().map { $0.element.numbered(start + $0.offset) }
    }
}

public extension Array where Element == TaskChatMessage {
    mutating func insertInTranscript(_ message: TaskChatMessage) {
        let next = lastIndex { $0.orderInTranscript <= message.orderInTranscript }.map { $0 + 1 } ?? startIndex
        insert(message, at: next)
    }
}

/// Quoting a specific message, so a reply in a long group chat is not ambiguous.
public enum TaskChatReply {
    /// The message this one answers: the one the user picked, otherwise the request a bot replied to.
    public static func quotedMessageID(for message: TaskChatMessage) -> UUID? {
        message.replyToMessageID ?? message.originalUserMessageID
    }

    /// The quoted message, if it is still in the room.
    public static func quotedMessage(for message: TaskChatMessage,
                                    in messages: [TaskChatMessage]) -> TaskChatMessage? {
        guard let id = quotedMessageID(for: message) else { return nil }
        return messages.first { $0.id == id }
    }

    /// How a speaker is named in the agent's prompt. Notices are not attributed to anyone.
    public static func speaker(of message: TaskChatMessage) -> String? {
        switch message.author {
        case .user: return "User"
        case let .bot(_, name, _, _, _):
            let speaker = String(reflecting: name)
            return message.isPartialReply == true ? "\(speaker) (partial reply)" : speaker
        case .notice: return nil
        }
    }

    /// A short quote preview. Attachments stand in when the message has no text.
    public static func preview(of message: TaskChatMessage, limit: Int = 200) -> String {
        let readable = quotableText(of: message)
        let text = readable.isEmpty ? (message.attachmentNames ?? []).joined(separator: ", ") : readable
        return singleLine(text, limit: limit)
    }

    private static func singleLine(_ text: String, limit: Int) -> String {
        let flat = text.split(whereSeparator: \.isNewline).joined(separator: " ")
            .trimmingCharacters(in: .whitespaces)
        guard flat.count > limit else { return flat }
        return flat.prefix(limit).trimmingCharacters(in: .whitespaces) + "…"
    }

    public struct QuotePreview {
        public let text: String
        public let accessibilityText: String
        public let imageCount: Int
        public let thumbnail: Data?
    }

    /// The text and image hint shared by transcript quotes and the composer.
    public static func quotePreview(of message: TaskChatMessage, limit: Int = 600) -> QuotePreview {
        let previews = message.attachmentPreviews ?? []
        var imageCount = 0
        var thumbnail: Data?
        var files: [String] = []
        for (index, name) in (message.attachmentNames ?? []).enumerated() {
            let preview = previews.indices.contains(index) ? previews[index] : nil
            if preview != nil || hasImageExtension(name) {
                imageCount += 1
                thumbnail = thumbnail ?? preview
            } else {
                files.append(name)
            }
        }

        let readable = quotableText(of: message).trimmingCharacters(in: .whitespacesAndNewlines)
        let imageSummary = imageCount == 1 ? "1 image" : "\(imageCount) images"
        let attachments = imageCount > 0 ? [imageSummary] + files : files
        let text = readable.isEmpty ? attachments.joined(separator: ", ") : readable
        let shortText = singleLine(text, limit: 200)
        let accessibilityText = imageCount > 0 && !readable.isEmpty ? "\(imageSummary), \(shortText)" : shortText
        let body = text.count > limit
            ? text.prefix(limit).trimmingCharacters(in: .whitespacesAndNewlines) + "…"
            : text
        return QuotePreview(text: body, accessibilityText: accessibilityText, imageCount: imageCount,
                            thumbnail: thumbnail)
    }

    private static func hasImageExtension(_ name: String) -> Bool {
        #if canImport(UniformTypeIdentifiers)
        UTType(filenameExtension: (name as NSString).pathExtension)?.conforms(to: .image) == true
        #else
        false
        #endif
    }

    /// A standalone draft collapses to its summary.
    private static func quotableText(of message: TaskChatMessage) -> String {
        if message.agentAuthorID != nil, let email = ChatEmailDraft.parseReply(message.text) {
            let prose = [email.before, email.after].map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            return prose.isEmpty ? email.draft.summary : prose.joined(separator: "\n\n")
        }
        let text = message.agentAuthorID.flatMap { _ in
            ChatSlackReplyDraft(reply: message.text).map { ChatDraft.slackReply($0).summary }
        } ?? message.text
        return strippingOpenUIPayload(text)
    }

    /// A message can carry a draft card's source as a fenced block; quoting that payload shows the
    /// reader machine text, so the fence is dropped and the prose around it is kept.
    static func strippingOpenUIPayload(_ text: String) -> String {
        guard text.contains("```openui") else { return text }
        var kept: [String] = []
        var insideFence = false
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed == "```openui" {
                insideFence = true
            } else if insideFence, trimmed == "```" {
                insideFence = false
            } else if !insideFence {
                kept.append(String(line))
            }
        }
        return kept.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Tells the agent which earlier message the user answered. Group history is capped, so the
    /// quoted message may be older than what the prompt already carries.
    public static func promptContext(for message: TaskChatMessage, in messages: [TaskChatMessage],
                                     limit: Int = 4_000,
                                     referenceText: (TaskChatMessage) -> String = { $0.text }) -> String {
        guard message.replyToMessageID != nil,
              let quoted = quotedMessage(for: message, in: messages) else { return "" }
        let speaker = speaker(of: quoted).map { "\($0) " } ?? ""
        let reference = referenceText(quoted)
        let text = reference.isEmpty ? preview(of: quoted) : String(reference.prefix(limit))
        return """


            The user sent this message as a reply to the earlier message below. Answer it in that context, \
            even if that message is not in the history above:
            \(speaker)\(String(reflecting: text))
            """
    }
}

/// Shared chat members can work on the same physical computer.
public enum TaskComputerID: Hashable, Sendable {
    case sandbox
    case thisMac
    case sai(endpoint: URL, machine: String)
    case box(endpoint: URL, name: String?)

    public init?(location: AgentLocation, computer: CloudComputer?, endpoint: URL?, machine: String?, box: String?) {
        switch location {
        case .linuxVM: self = .sandbox
        case .thisMac: self = .thisMac
        case .cloud:
            guard let computer, let endpoint else { return nil }
            switch computer {
            case .sai: self = .sai(endpoint: endpoint, machine: machine ?? "")
            case .box:
                let name = box?.trimmingCharacters(in: .whitespacesAndNewlines)
                self = .box(endpoint: endpoint, name: name?.isEmpty == false ? name : nil)
            }
        }
    }

    public func conflicts(with other: Self) -> Bool {
        // Local desktop tools coordinate foreground access during the turn.
        self != .thisMac && self != .sandbox && sharesDesktop(with: other)
    }

    public func sharesDesktop(with other: Self) -> Bool {
        if case let .box(endpoint, name) = self, case let .box(otherEndpoint, otherName) = other {
            // The default Box can refer to a named Box on the same endpoint.
            return endpoint == otherEndpoint && (name == nil || otherName == nil || name == otherName)
        }
        return self == other
    }
}

public enum TaskChatRouting {
    private static let locale = Locale(identifier: "en_US_POSIX")
    private static let slugSeparators = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyz0123456789").inverted
    private static let mentionStart = try! NSRegularExpression(pattern: #"(?<![\p{L}\p{N}\p{M}_@./=\\])@(?=[\p{L}\p{N}\p{M}_-])"#)
    private static let inlineCode = try! NSRegularExpression(pattern: #"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)"#)
    private static let continuation = try! NSRegularExpression(
        pattern: #"(?i)\A(?:please[ \t,]+)?(?:continue|keep[ \t]+going|go[ \t]+on)(?:[ \t,]+please)?[ \t]*[.!?…]*\z"#)
    private static let maximumRepliesPerMember = 2

    public static func members(for bots: [(id: UUID, name: String)], retaining existing: [TaskChatMember] = [],
                               reservedHandles: Set<String> = []) -> [TaskChatMember] {
        var ids = Set<UUID>()
        var handles = reservedHandles.union(existing.map(\.handle))
        var members: [TaskChatMember] = []
        for bot in bots where ids.insert(bot.id).inserted {
            if let match = existing.first(where: { $0.id == bot.id }) {
                // The handle and the member's role in this group survive a re-save of the members.
                members.append(TaskChatMember(id: bot.id, name: bot.name, handle: match.handle,
                                              groupRole: match.groupRole))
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

    public enum ComposerAction: Equatable {
        case completeMention(UUID)
        case send
        case none
    }

    public static func composerAction(highlightedMember: UUID?, suggestedMember: UUID?,
                                      hasUnfinishedMention: Bool, canSend: Bool) -> ComposerAction {
        if let highlightedMember { return .completeMention(highlightedMember) }
        if hasUnfinishedMention {
            return suggestedMember.map(ComposerAction.completeMention) ?? .none
        }
        return canSend ? .send : .none
    }

    public static func canStartReply(to memberID: UUID, allowsParallelReply: Bool, activeMembers: Set<UUID>,
                                     waitingMembers: Set<UUID>, earlierReplyIsWaiting: Bool) -> Bool {
        if allowsParallelReply {
            return !activeMembers.contains(memberID) && !waitingMembers.contains(memberID)
        }
        return activeMembers.isEmpty && !earlierReplyIsWaiting
    }

    /// A message with no resolved agent mentions goes to the roster.
    public static func userRecipients(in text: String, members: [TaskChatMember], reservedHandles: Set<String> = []) -> [UUID]? {
        guard let recipients = addressedRecipients(in: text, members: members, reservedHandles: reservedHandles) else { return nil }
        return recipients.isEmpty ? nextRecipients(members.map(\.id), members: members, excluding: []) : recipients
    }

    /// A quoted agent reply keeps the quoted agent and adds everyone the text mentions, so a reply
    /// can pull in a second member without dropping the one it answers. Unknown handles stay in
    /// the message text. Nil means the quoted agent has left the room. An empty result leaves
    /// the choice to the caller.
    public static func addressedRecipients(in text: String, members: [TaskChatMember], reservedHandles: Set<String> = [],
                                           replyingTo agentID: UUID? = nil) -> [UUID]? {
        let mentioned = mentions(in: text, members: members, reservedHandles: reservedHandles).map(\.id)
        guard let agentID else {
            return nextRecipients(mentioned, members: members, excluding: [])
        }
        guard members.contains(where: { $0.id == agentID }) else { return nil }
        return nextRecipients([agentID] + mentioned, members: members, excluding: [])
    }

    public static func mentionRanges(in text: String, members: [TaskChatMember],
                                     reservedHandles: Set<String> = []) -> [Range<String.Index>] {
        mentions(in: text, members: members, reservedHandles: reservedHandles).map(\.range)
    }

    /// A bare instruction to resume the previous request, without replacing or redirecting it.
    public static func isContinuationRequest(_ text: String) -> Bool {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return continuation.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    private static func mentions(in text: String, members: [TaskChatMember],
                                 reservedHandles: Set<String>) -> [(id: UUID, range: Range<String.Index>)] {
        let handles = aliases(for: members, using: \.handle)
        let names = aliases(for: members, using: \.name).filter { !reservedHandles.contains($0.key) }
        // Handles remain authoritative when somebody's display name is spelled the same way.
        let targets = handles.merging(names) { handle, _ in handle }
        let tokens = targets.keys.sorted { $0.count > $1.count }
        var resolved: [(UUID, Range<String.Index>)] = []
        for line in routableLines(in: text) {
            let bounds = NSRange(line.startIndex..<line.endIndex, in: text)
            let code = inlineCode.matches(in: text, range: bounds).map(\.range)
            for match in mentionStart.matches(in: text, range: bounds) {
                guard !code.contains(where: { NSLocationInRange(match.range.location, $0) }),
                      let start = Range(match.range, in: text) else { continue }
                let tail = text[start.upperBound..<line.endIndex]
                let tokensAtStart = tokens.lazy.compactMap { token in
                    mentionEnd(for: token, in: tail).map { (token, $0) }
                }
                if let (token, end) = tokensAtStart.first, let ids = targets[token], ids.count == 1, let id = ids.first {
                    resolved.append((id, start.lowerBound..<end))
                }
            }
        }
        return resolved
    }

    /// A bot addresses another bot with a standalone, nonempty @handle: request line.
    public static func botRecipients(in text: String, members: [TaskChatMember]) -> [UUID] {
        let handles = aliases(for: members, using: \.handle)
        let recipients = botDirectives(in: text).compactMap { directive -> UUID? in
            guard let ids = handles[directive.handle], ids.count == 1 else { return nil }
            return ids.first
        }
        return nextRecipients(recipients, members: members, excluding: [])
    }

    /// The text addressed to this handle, in the order the sender wrote the requests.
    public static func botRequest(in text: String, to member: TaskChatMember) -> String? {
        botHandoff(in: text, to: member)?.text
    }

    public static func botHandoff(in text: String, to member: TaskChatMember) -> (text: String, needsReply: Bool)? {
        let handle = folded(member.handle)
        let requests = botDirectives(in: text).filter { $0.handle == handle }
        guard !requests.isEmpty else { return nil }
        return (requests.map(\.request).joined(separator: "\n"), requests.contains(where: \.needsReply))
    }

    private static func botDirectives(in text: String) -> [(handle: String, request: String, needsReply: Bool)] {
        routableLines(in: text).compactMap { line in
            guard line.first == "@", let separator = line.firstIndex(of: ":") else { return nil }
            let handle = folded(String(line[line.index(after: line.startIndex)..<separator]))
            let body = line[line.index(after: separator)...].trimmingCharacters(in: .whitespacesAndNewlines)
            let queueMarker = "[queue]"
            let queued = body == queueMarker || body.hasPrefix(queueMarker + " ")
            let request = queued ? body.dropFirst(queueMarker.count).trimmingCharacters(in: .whitespaces) : body
            guard !handle.isEmpty, !request.isEmpty else { return nil }
            return (handle, request, !queued)
        }
    }

    /// Keep the order of distinct, eligible recipients.
    public static func nextRecipients(_ candidates: [UUID], members: [TaskChatMember], excluding scheduled: Set<UUID>) -> [UUID] {
        let membership = Set(members.map(\.id))
        var seen = scheduled
        return candidates.filter { membership.contains($0) && seen.insert($0).inserted }
    }

    /// A pending user reply can take the bot’s request. Give members who already replied a
    /// follow-up without allowing a bot exchange to keep a user message running indefinitely.
    public static func followUps(in text: String, from sender: UUID, members: [TaskChatMember],
                                 queuedUserReplies: Set<UUID>, scheduledReplies: [UUID: Int])
        -> (redirect: Set<UUID>, enqueue: [UUID], limited: [UUID]) {
        var redirect = Set<UUID>()
        var enqueue: [UUID] = []
        var limited: [UUID] = []
        for id in botRecipients(in: text, members: members) where id != sender {
            if queuedUserReplies.contains(id) {
                redirect.insert(id)
            } else if scheduledReplies[id, default: 0] < maximumRepliesPerMember {
                enqueue.append(id)
            } else {
                limited.append(id)
            }
        }
        return (redirect, enqueue, limited)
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

    private static func mentionEnd(for token: String, in tail: Substring) -> String.Index? {
        guard let range = tail.range(of: token, options: [.anchored, .caseInsensitive], locale: locale) else { return nil }
        guard range.upperBound < tail.endIndex else { return range.upperBound }
        let next = tail[range.upperBound]
        guard !next.isLetter, !next.isNumber, next != "_", next != "-", next != "@" else { return nil }
        return range.upperBound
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

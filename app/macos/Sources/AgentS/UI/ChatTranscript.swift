import AgentSCore
import Foundation

/// The rendered rows of a conversation, with adjacent tool steps shown as one activity.
struct ChatTranscript {
    struct Row: Identifiable {
        let id: String
        let content: Content
        let isCurrentTurn: Bool
        let didCompleteTurn: Bool
    }

    enum Content {
        case message(ChatItem)
        case activity(ArraySlice<ChatItem>)
    }

    let rows: [Row]
    let lastItem: ChatItem?

    let editableEmailDraftID: String?
    private let earlierEmailDraftID: String?

    private static func lastEmailDraft(in rows: ArraySlice<Row>) -> String? {
        rows.last { row in
            guard case let .message(item) = row.content, item.kind == .agent else { return false }
            return ChatEmailDraft(reply: item.text) != nil
        }?.id
    }

    init(_ items: [ChatItem]) {
        // Streaming can begin with line breaks. Keep them in the source in case text follows.
        let items = items.filter { !$0.isBlankAssistantMessage }
        lastItem = items.last
        let turnStart = items.lastIndex { $0.kind == .user && $0.isSteering != true }
        var rows: [Row] = []
        var index = items.startIndex
        var didCompleteTurn = false

        while index < items.endIndex {
            let item = items[index]
            if item.kind == .user, item.isSteering != true {
                if case .completed = item.turnProvenance { didCompleteTurn = true }
                else { didCompleteTurn = false }
            }
            let isCurrentTurn = turnStart.map { index >= $0 } ?? false
            let content: Content

            if case .step = item.kind {
                var end = index + 1
                while end < items.endIndex, case .step = items[end].kind {
                    end += 1
                }
                content = .activity(items[index..<end])
                index = end
            } else {
                content = .message(item)
                index += 1
            }

            rows.append(Row(id: item.id, content: content, isCurrentTurn: isCurrentTurn,
                            didCompleteTurn: didCompleteTurn))
        }

        self.rows = rows
        earlierEmailDraftID = Self.lastEmailDraft(in: rows.dropLast())
        editableEmailDraftID = lastItem.flatMap(Self.emailDraftID) ?? earlierEmailDraftID
    }

    private init(rows: [Row], lastItem: ChatItem, earlierEmailDraftID: String?) {
        self.rows = rows
        self.lastItem = lastItem
        self.earlierEmailDraftID = earlierEmailDraftID
        editableEmailDraftID = Self.emailDraftID(lastItem) ?? earlierEmailDraftID
    }

    private static func emailDraftID(_ item: ChatItem) -> String? {
        item.kind == .agent && ChatEmailDraft(reply: item.text) != nil ? item.id : nil
    }

    /// Text deltas only change the last row while the session's structural revision is unchanged.
    func updatingLastReply(_ item: ChatItem?) -> Self {
        guard let item, item.kind == .agent, item != lastItem,
              let row = rows.last, item.id == row.id else { return self }
        var updated = rows
        updated[updated.count - 1] = Row(id: row.id, content: .message(item),
                                        isCurrentTurn: row.isCurrentTurn, didCompleteTurn: row.didCompleteTurn)
        return Self(rows: updated, lastItem: item, earlierEmailDraftID: earlierEmailDraftID)
    }
}

/// Keep the transcript projection across text-only batches and unrelated composer updates.
@MainActor
final class ChatTranscriptCache {
    private var agentID: UUID?
    private var revision: Int?
    private var transcript = ChatTranscript([])

    func read(_ agent: AgentSession) -> ChatTranscript {
        if agentID != agent.id || revision != agent.transcriptRevision {
            agentID = agent.id
            revision = agent.transcriptRevision
            transcript = ChatTranscript(agent.items)
        } else {
            transcript = transcript.updatingLastReply(agent.items.last)
        }
        return transcript
    }
}

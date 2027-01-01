import AgentSCore
import CryptoKit
import Foundation

/// Adapts individual messages to the task transcript. Tool calls and approvals stay in Chat.
struct IndividualTaskTranscript {
    let messages: [TaskChatMessage]
    let sourceIDs: [UUID: String]
    let locations: [UUID: AgentLocation]
    let activeRequestID: UUID?

    @MainActor init(_ agent: AgentSession, endingAt itemID: String? = nil) {
        let config = agent.config
        let author = TaskChatMessage.Author.bot(id: agent.id, name: config.name,
            avatarColor: config.avatarColor, avatarImage: config.avatarImage, harness: config.harness)
        var messages: [TaskChatMessage] = []
        var sourceIDs: [UUID: String] = [:]
        var locations: [UUID: AgentLocation] = [:]
        var requestID: UUID?
        var location: AgentLocation = .cloud
        var isPartial = false
        let source = agent.items
        let positions: Range<Int>
        if let itemID {
            if let end = source.lastIndex(where: { $0.id == itemID }),
               source[end].kind == .user || source[end].kind == .agent {
                let start = source[...end].lastIndex { $0.kind == .user && $0.isSteering != true } ?? 0
                positions = start..<(end + 1)
            } else {
                positions = 0..<0
            }
        } else {
            positions = source.indices
        }
        for position in positions {
            let item = source[position]
            let id = Self.messageID(for: item.id)
            let message: TaskChatMessage
            switch item.kind {
            case .user:
                if item.isSteering != true {
                    requestID = id
                    switch item.turnProvenance {
                    case let .completed(route):
                        location = route?.privacy.location ?? item.taskComputerLocation ?? .cloud
                        isPartial = false
                    case .incomplete:
                        location = item.taskComputerLocation ?? .cloud
                        isPartial = true
                    case nil:
                        location = item.taskComputerLocation ?? .cloud
                        isPartial = false
                    }
                }
                message = TaskChatMessage(id: id, author: .user, text: item.text,
                    attachmentNames: item.attachmentNames, attachmentPreviews: item.attachmentPreviews,
                    replyToMessageID: item.isSteering == true ? requestID : nil,
                    requestMessageID: requestID, attachmentBatchID: item.attachmentBatchID, transcriptOrder: position)
            case .agent where requestID != nil && !item.isBlankAssistantMessage:
                message = TaskChatMessage(id: id, author: author, text: item.text,
                    requestMessageID: requestID, transcriptOrder: position, isPartialReply: isPartial)
                locations[id] = location
            default:
                continue
            }
            messages.append(message)
            sourceIDs[id] = item.id
        }
        self.messages = messages
        self.sourceIDs = sourceIDs
        self.locations = locations
        activeRequestID = agent.activeIndividualTaskRequestID.map(Self.messageID(for:))
    }

    static func messageID(for sourceID: String) -> UUID {
        if let uuid = UUID(uuidString: sourceID) { return uuid }
        // Streaming response IDs can include the turn and segment IDs. Keep those rows stable.
        let bytes = Array(SHA256.hash(data: Data(sourceID.utf8)).prefix(16))
        return UUID(uuid: (bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                           bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]))
    }
}

@concurrent
func recognizeChatTask(at position: Int, in messages: [TaskChatMessage],
                       index: GroupChatTaskIndex, summarizingSavedTask: Bool = false) async -> GroupChatTaskRecognition.Result {
    let context = index.recognitionContext(at: position, in: messages)
    if let immediate = GroupChatTaskRecognition.immediateResult(for: context) { return immediate }
    if messages[position].text.allSatisfy(\.isWhitespace) { return .conversation }
    let instructions = summarizingSavedTask
        ? GroupChatTaskRecognition.savedTaskInstructions
        : GroupChatTaskRecognition.instructions
    let response = try? await HandoffDraftService.draft(instructions: instructions,
        prompt: GroupChatTaskRecognition.prompt(for: context), using: .onDevice)
    return response.flatMap {
        GroupChatTaskRecognition.result(from: $0, in: context, summarizingSavedTask: summarizingSavedTask)
    } ?? GroupChatTaskRecognition.fallback(for: context)
}

@concurrent
func summarizeSavedChatTasks(in messages: [TaskChatMessage], index: GroupChatTaskIndex) async
    -> [(GroupChatTask, GroupChatTaskRecognition.Result)] {
    let requests = Dictionary(messages.enumerated().filter { $0.element.author == .user }
        .map { ($0.element.id, $0.offset) }, uniquingKeysWith: { first, _ in first })
    var summaries: [(GroupChatTask, GroupChatTaskRecognition.Result)] = []
    for task in index.tasks {
        guard let position = requests[task.id], index.needsSummary(for: task, request: messages[position]) else { continue }
        // The task is already indexed. Ask for its presentation without comparing against itself.
        let result = await recognizeChatTask(at: position, in: messages, index: GroupChatTaskIndex(), summarizingSavedTask: true)
        if case let .new(_, summary) = result, summary != nil { summaries.append((task, result)) }
    }
    return summaries
}

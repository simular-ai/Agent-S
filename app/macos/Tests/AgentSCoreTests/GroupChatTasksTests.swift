import AgentSCore
import Foundation
import Testing
#if canImport(FoundationModels)
import FoundationModels
#endif

private typealias Recognition = GroupChatTaskRecognition

struct GroupChatTasksTests {
    @Test func usesGeneratedPresentationAndFallsBackForMissingOrCopiedValues() {
        let context = Recognition.Context(message: "@codex-local add a dark mode toggle\nKeep the current default.",
                                          candidates: [clipboard])
        #expect(Recognition.immediateResult(for: context) == nil)
        let fallback: Recognition.Result = .new("add a dark mode toggle",
            summary: "add a dark mode toggle Keep the current default.")
        #expect(Recognition.result(from: copiedTitleResponse, in: context) == fallback)
        #expect(Recognition.result(from: #"{"action":"new"}"#, in: context) == fallback)
        let response = #"{"action":"new","title":"Add a dark mode toggle","summary":"Add a dark mode toggle while keeping the current default."}"#
        let firstTask = Recognition.Context(message: context.message)
        #expect(Recognition.immediateResult(for: firstTask) == nil)
        #expect(Recognition.result(from: response, in: firstTask) ==
            .new("Add a dark mode toggle", summary: "Add a dark mode toggle while keeping the current default."))
        #expect(!Recognition.instructions.contains(clipboard.title))

        let approval = Recognition.Context(message: "ok build it",
            history: ["User: Can we add a Tasks tab?", "Assistant: Add a Tasks tab with related conversations."],
            candidates: [clipboard], hasUntrackedProposal: true)
        #expect(Recognition.result(from: copiedTitleResponse, in: approval) == .new("add a Tasks tab", summary: "Can we add a Tasks tab?"))
    }

    @Test func updatesLegacyPresentationWithoutChangingStatusOrOverwritingAnEditedTitle() throws {
        let request = TaskChatMessage(author: .user, text: "Can you add a toggle? Keep the default.")
        var index = GroupChatTaskIndex()
        index.record(.new("Can you add a toggle? Keep the default."), for: request.id)
        index.tasks[0].status = .done
        let original = try #require(index.tasks.first)
        #expect(index.needsSummary(for: original, request: request))
        let response = #"{"title":"Add a toggle","summary":"Add a toggle and keep the current default."}"#
        let context = Recognition.Context(message: request.text)
        let presentation = try #require(Recognition.result(from: response, in: context, summarizingSavedTask: true))
        var editedIndex = index
        editedIndex.tasks[0].title = "User-chosen title"
        let appliedToEdited = editedIndex.applySummary(presentation, to: original)
        let applied = index.applySummary(presentation, to: original)
        #expect(!appliedToEdited)
        #expect(applied)

        let saved = try JSONDecoder().decode(GroupChatTaskIndex.self, from: JSONEncoder().encode(index))
        #expect(saved.tasks.first?.summary == "Add a toggle and keep the current default.")
        #expect(saved.tasks.first?.status == .done)
        #expect(saved.taskID(for: request) == request.id)
    }

    @Test(arguments: ["go or rust?", "done", "ok approve it", "it's merged", "no need to create", "or merge them"])
    func shorthandDoesNotCreateANewTask(_ message: String) {
        let context = Recognition.Context(message: message, candidates: [routing], recentTaskID: routing.taskID)
        #expect(Recognition.result(from: copiedTitleResponse, in: context) == .link(routing.taskID))
        let ambiguous = Recognition.Context(message: message, candidates: [routing, clipboard],
                                            recentTaskID: routing.taskID)
        #expect(Recognition.result(from: copiedTitleResponse, in: ambiguous) == .conversation)
    }

    @Test func recoversTaskTitlesThatCopiedTheClassifierExample() {
        var index = GroupChatTaskIndex()
        let pr = UUID()
        let release = UUID()
        let unrecoverable = UUID()
        let kept = UUID()
        index.tasks = [
            GroupChatTask(id: pr, title: Recognition.copiedExampleTitle),
            GroupChatTask(id: release, title: "  fix local vm CLIPBOARD "),
            GroupChatTask(id: unrecoverable, title: Recognition.copiedExampleTitle),
            GroupChatTask(id: kept, title: "Draft release notes"),
        ]
        var texts = [pr: "@codex-local create PRs for the latest updates",
                     release: "what's needed to do a new release?",
                     kept: "Draft release notes"]
        #expect(index.retitleCopiedExampleTasks(requestTexts: texts) == 2)
        #expect(index.tasks.map(\.title) == ["create PRs for the latest updates",
                                             "what's needed to do a new release?",
                                             Recognition.copiedExampleTitle,
                                             "Draft release notes"])
        // A request that reads like the example keeps its title, and a second pass changes nothing.
        texts[unrecoverable] = Recognition.copiedExampleTitle
        #expect(index.retitleCopiedExampleTasks(requestTexts: texts) == 0)
        #expect(index.tasks[2].title == Recognition.copiedExampleTitle)
    }

    @Test func recoversTaskTitlesFromTheRoomRequestRatherThanAReply() {
        var index = GroupChatTaskIndex()
        let request = UUID()
        let reply = UUID()
        index.tasks = [GroupChatTask(id: request, title: Recognition.copiedExampleTitle)]
        let author = TaskChatMessage.Author.bot(id: UUID(), name: "Codex", avatarColor: nil, avatarImage: nil)
        let messages = [
            TaskChatMessage(id: reply, author: author, text: Recognition.copiedExampleTitle, requestMessageID: request),
            TaskChatMessage(id: request, author: .user, text: "fix the clipboard regression in the local VM"),
        ]
        #expect(index.retitleCopiedExampleTasks(in: messages) == 1)
        #expect(index.tasks.first?.title == "fix the clipboard regression in the local VM")
    }

    @Test func deduplicatesAutomaticTasksAndAllowsManualTasksWithTheSameTitle() {
        var index = GroupChatTaskIndex()
        let original = UUID()
        let second = UUID()
        index.record(.new("Draft release notes"), for: original)
        index.record(.new("draft  release NOTES"), for: second)
        #expect(index.tasks.map(\.id) == [original])
        #expect(index.taskID(forRequest: second) == original)

        let manual = index.create(title: "Draft release notes", for: UUID())
        #expect(index.tasks.map(\.id) == [original, manual])
        let ambiguous = UUID()
        index.record(.new("Draft release notes"), for: ambiguous)
        #expect(index.decisions[ambiguous] == .conversation)

        for position in index.tasks.indices { index.tasks[position].status = .done }
        let repeatRequest = UUID()
        index.record(.new("Draft release notes"), for: repeatRequest)
        #expect(index.taskID(forRequest: repeatRequest) == repeatRequest)
    }

    @Test func repeatedModelTitleDoesNotPolluteChatTaskHistory() throws {
        let requests = [
            "Add search", "Build installer", "Check licensing", "Create roadmap", "Debug notifications",
            "Deploy staging", "Draft newsletter", "Fix authentication", "Implement pagination", "Install fonts",
            "Investigate telemetry", "Prepare slides", "Publish changelog", "Rebuild cache", "Remove banner",
            "Repair indexing", "Replace icons", "Restore backup", "Review contracts", "Verify exports",
        ]
        let messages = requests.map { TaskChatMessage(author: .user, text: $0) }
        var index = GroupChatTaskIndex()
        for (position, message) in messages.enumerated() {
            let context = index.recognitionContext(at: position, in: messages)
            let result = try #require(Recognition.result(from: copiedTitleResponse, in: context))
            index.record(result, for: message.id)
        }
        #expect(index.tasks.map(\.title) == requests)
    }

    @Test func tracksCompletedRepliesIndividuallyAcrossReloads() {
        let author = TaskChatMessage.Author.bot(id: UUID(), name: "Codex", avatarColor: nil, avatarImage: nil)
        let request = TaskChatMessage(author: .user, text: "Check the release")
        let notice = TaskChatMessage(author: .notice, text: "Agent stopped")
        let reply = TaskChatMessage(author: author, text: "Build passed", transcriptOrder: 2)
        let lateReply = TaskChatMessage(author: author, text: "Review passed", transcriptOrder: 1)
        let partial = TaskChatMessage(id: lateReply.id, author: author, text: "Reviewing", isPartialReply: true)
        var receipts = ChatTaskReadReceipts()
        #expect(receipts.isUnread(reply))
        #expect(!receipts.isUnread(request))
        #expect(!receipts.isUnread(notice))
        #expect(!receipts.isUnread(partial))
        receipts.markRead([reply.id])

        var reloaded = ChatTaskReadReceipts(rawValue: receipts.rawValue)
        #expect(!reloaded.isUnread(reply))
        #expect(reloaded.isUnread(lateReply))
        reloaded.markRead([lateReply.id])
        #expect(!reloaded.isUnread(lateReply))
        #expect(!reloaded.isUnread(reply))
    }

    @Test func decodesEarlierMessagesAndKeepsRepliesWithTheirRequest() throws {
        let original = TaskChatMessage(author: .user, text: "Fix the clipboard")
        let other = TaskChatMessage(author: .user, text: "Benchmark routing")
        let resumed = TaskChatMessage(author: .user, text: "Continue")
        let author = TaskChatMessage.Author.bot(id: UUID(), name: "Codex", avatarColor: nil, avatarImage: nil)
        // Earlier transcripts have only the original request ID.
        let legacyData = Data("""
            {"id":"\(UUID())","author":{"bot":{"id":"\(UUID())","name":"Codex"}},
             "text":"Fixed","originalUserMessageID":"\(original.id)"}
            """.utf8)
        let legacy = try JSONDecoder().decode(TaskChatMessage.self, from: legacyData)
        let continued = TaskChatMessage(author: author, text: "Merged", originalUserMessageID: original.id,
                                        requestMessageID: resumed.id)
        let notice = TaskChatMessage(author: .notice, text: "Agent stopped", requestMessageID: resumed.id)
        let messages = [original, legacy, other, resumed, continued, notice]
        var index = GroupChatTaskIndex()
        let clipboard = index.create(title: "Clipboard", for: original.id)
        let benchmark = index.create(title: "Benchmark", for: other.id)
        index.record(.followUp(index.parent(for: legacy)), for: resumed.id)
        #expect(index.messages(for: clipboard, in: messages) == [original, legacy, resumed, continued, notice])

        // Moving a reply moves its actual dispatch, including sibling replies and notices.
        index.assign(to: benchmark, requestID: index.requestID(for: continued))
        #expect(index.messages(for: clipboard, in: messages) == [original, legacy])
        #expect(index.messages(for: benchmark, in: messages) == [other, resumed, continued, notice])
        let stored = try JSONDecoder().decode(GroupChatTaskIndex.self, from: JSONEncoder().encode(index))
        #expect(stored.messages(for: benchmark, in: messages) == [other, resumed, continued, notice])
        #expect(TaskChatReply.quotedMessageID(for: continued) == original.id)
    }

    @Test func linksDirectlyToATaskAndPreservesExplicitRepliesAcrossReloads() throws {
        let start = TaskChatMessage(author: .user, text: "Draft the release notes")
        let author = TaskChatMessage.Author.bot(id: UUID(), name: "Codex", avatarColor: nil, avatarImage: nil)
        let draft = TaskChatMessage(author: author, text: "Here are the release notes", requestMessageID: start.id)
        let unrelated = TaskChatMessage(author: .user, text: "Review clipboard behavior")
        let review = TaskChatMessage(author: author, text: "Clipboard review", requestMessageID: unrelated.id)
        let edit = TaskChatMessage(author: .user, text: "Make the release notes shorter")
        let revised = TaskChatMessage(author: author, text: "Shorter draft", requestMessageID: edit.id)
        let quoted = TaskChatMessage(author: .user, text: "Use this", replyToMessageID: revised.id)
        let transcript = [start, draft, unrelated, review, edit, revised, quoted]
        var index = GroupChatTaskIndex()
        index.record(.new("Release notes"), for: start.id)
        index.record(.new("Clipboard"), for: unrelated.id)
        let context = index.recognitionContext(at: 4, in: transcript)
        let draftNumber = try #require(context.candidates.firstIndex { $0.taskID == start.id }) + 1
        let result = try #require(Recognition.result(from: #"{"action":"link","task":\#(draftNumber)}"#, in: context))
        index.record(result, for: edit.id)
        let explicit = try #require(Recognition.immediateResult(for: index.recognitionContext(at: 6, in: transcript)))
        index.record(explicit, for: quoted.id)
        let reloaded = try JSONDecoder().decode(GroupChatTaskIndex.self, from: JSONEncoder().encode(index))
        #expect(reloaded.decisions[edit.id] == .linked(start.id))
        #expect(reloaded.parentMessageID(for: edit.id) == nil)
        #expect(reloaded.parentMessageID(for: quoted.id) == revised.id)
        #expect(reloaded.taskID(forRequest: quoted.id) == start.id)
        #expect(reloaded.messages(for: start.id, in: transcript) == [start, draft, edit, revised, quoted])

        var moved = reloaded
        moved.assign(to: unrelated.id, requestID: start.id)
        #expect(moved.taskID(for: edit) == start.id)
        #expect(moved.taskID(for: quoted) == start.id)
    }

    @Test func followsAnUnclassifiedParentAndHonorsManualMoves() {
        let root = TaskChatMessage(author: .user, text: "Draft the release notes")
        let child = TaskChatMessage(author: .user, text: "Keep it short")
        var index = GroupChatTaskIndex()
        index.record(.followUp(index.parent(for: root)), for: child.id)
        #expect(index.taskID(for: child) == nil)
        index.record(.new("Release notes"), for: root.id)
        #expect(index.taskID(for: child) == root.id)

        index.recordFollowUp(to: index.parent(for: child), for: root.id)
        #expect(index.taskID(for: child) == root.id)
        index.assign(to: nil, requestID: child.id)
        index.recordFollowUp(to: index.parent(for: root), for: child.id)
        index.record(.new("Late classification"), for: child.id)
        #expect(index.taskID(for: child) == nil)
        #expect(index.tasks.count == 1)
    }

    @Test func legacySuggestionsDecodeAsConversationMembership() throws {
        let request = UUID()
        let task = UUID()
        let saved = Data(#"{"tasks":[],"decisions":["\#(request)",{"suggested":{"_0":"\#(task)"}}]}"#.utf8)
        let index = try JSONDecoder().decode(GroupChatTaskIndex.self, from: saved)
        #expect(index.taskID(forRequest: request) == nil)
        #expect(index.decisions[request] == .suggested(task))
    }

    @Test func excludesRepliesDeliveredAfterTheMessageWasSent() {
        let request = TaskChatMessage(author: .user, text: "Make a plan", sentAt: Date(timeIntervalSince1970: 1))
        let author = TaskChatMessage.Author.bot(id: UUID(), name: "Codex", avatarColor: nil, avatarImage: nil)
        let laterReply = TaskChatMessage(author: author, text: "The plan", requestMessageID: request.id,
                                       sentAt: Date(timeIntervalSince1970: 3))
        let next = TaskChatMessage(author: .user, text: "One more constraint", sentAt: Date(timeIntervalSince1970: 2))
        var index = GroupChatTaskIndex()
        index.record(.new("Planning"), for: request.id)
        // Group transcripts insert late replies alongside the original dispatch.
        let context = index.recognitionContext(at: 2, in: [request, laterReply, next])
        #expect(context.candidates.map(\.taskID) == [request.id])
        #expect(!Recognition.prompt(for: context).contains("The plan"))
    }

    @Test func usesDetailsNearTheEndOfLongRepliesAndRanksEachTaskOnce() throws {
        let root = TaskChatMessage(author: .user, text: "Benchmark classifier")
        let other = TaskChatMessage(author: .user, text: "Test keyboard routing")
        let author = TaskChatMessage.Author.bot(id: UUID(), name: "Codex", avatarColor: nil, avatarImage: nil)
        let opening = String(repeating: "We checked the setup and ran several experiments. ", count: 30)
        let replies = (0..<10).map { _ in
            TaskChatMessage(author: author, text: opening + " The hybrid benchmark uses Apple Intelligence.",
                            requestMessageID: root.id)
        }
        let followUp = TaskChatMessage(author: .user, text: "Which model did the hybrid benchmark use?")
        let transcript = [root] + replies + [other, followUp]
        var index = GroupChatTaskIndex()
        let taskID = index.create(title: "Compare classification approaches", for: root.id)
        index.record(.new("Keyboard routing"), for: other.id)
        let context = index.recognitionContext(at: transcript.count - 1, in: transcript)
        #expect(context.candidates.map(\.taskID) == [taskID, other.id])
        let candidate = try #require(context.candidates.first)
        #expect(candidate.title == "Compare classification approaches")
        #expect(candidate.request == root.text)
        #expect(candidate.excerpt.contains("Apple Intelligence"))
        #expect(candidate.excerpt.count <= 200)
        #expect(Recognition.fallback(for: context) == .link(taskID))
        #expect(Recognition.immediateResult(for: context) == .link(taskID))
        let result = try #require(Recognition.result(from: #"{"action":"link","task":1}"#, in: context))
        index.record(result, for: followUp.id)
        #expect(index.taskID(for: followUp) == taskID)
        #expect(index.parentMessageID(for: followUp.id) == nil)
    }

    @Test func leavesTiedTasksInConversation() {
        let first = candidate("Clipboard copy on Mac", "")
        let second = candidate("Clipboard copy on Windows", "")
        let context = Recognition.Context(message: "Verify clipboard copy", candidates: [first, second],
                                          recentTaskID: second.taskID)
        #expect(Recognition.fallback(for: context) == .conversation)
        #expect(Recognition.result(from: #"{"action":"link","task":2}"#, in: context) == .conversation)
    }

    @Test func validatesTaskNumbersAndLeavesAmbiguousShorthandInChat() {
        let context = Recognition.Context(message: "merge it", candidates: [clipboard, routing],
                                          recentTaskID: clipboard.taskID)
        #expect(Recognition.immediateResult(for: context) == .conversation)
        #expect(Recognition.fallback(for: context) == .conversation)
        let specific = Recognition.Context(message: "What about the clipboard?", candidates: [clipboard])
        #expect(Recognition.result(from: #"{"action":"link","task":10}"#, in: specific) == nil)
        #expect(Recognition.result(from: #"{"action":"new","title":"Merge it"}"#, in: context) == .conversation)
        let parent = GroupChatTaskIndex.Parent(messageID: UUID(), requestID: clipboard.taskID)
        let quoted = Recognition.Context(message: "merge it", candidates: [clipboard, routing],
                                         quotedParent: parent, recentTaskID: routing.taskID)
        #expect(Recognition.immediateResult(for: quoted) == .followUp(parent))
    }

    @Test func discardsAnAssignmentWhenTheTaskWasRemovedDuringInference() {
        var index = GroupChatTaskIndex()
        let root = UUID()
        let followUp = UUID()
        index.record(.new("Release notes"), for: root)
        index.assign(to: nil, requestID: root)
        index.record(.link(root), for: followUp)
        #expect(index.decisions[followUp] == .conversation)
        #expect(index.tasks.isEmpty)
    }

    @Test(arguments: cases.filter { $0.fallbackExpected != nil })
    fileprivate func ruleBasedRecognition(_ item: BenchmarkCase) {
        #expect(kind(Recognition.fallback(for: item.context)) == item.fallbackExpected, Comment(rawValue: item.name))
    }

    #if canImport(FoundationModels)
    @Test(.enabled(if: ProcessInfo.processInfo.environment["AGENT_S_RUN_TASK_RECOGNITION_BENCHMARK"] == "1"))
    func appleIntelligenceBenchmark() async throws {
        guard #available(macOS 26.0, *), SystemLanguageModel.default.isAvailable else {
            Issue.record("Apple Intelligence is unavailable on this Mac.")
            return
        }
        var modelHits = 0
        var fallbackHits = 0
        var invalid = 0
        var modelCalls = 0
        for item in cases {
            let parsed: Recognition.Result?
            if let immediate = Recognition.immediateResult(for: item.context) {
                parsed = immediate
            } else {
                modelCalls += 1
                let session = LanguageModelSession(model: .default, tools: []) { Recognition.instructions }
                let text = try? await session.respond(to: Recognition.prompt(for: item.context)).content
                parsed = text.flatMap { Recognition.result(from: $0, in: item.context) }
            }
            let fallback = Recognition.fallback(for: item.context)
            let actual = kind(parsed ?? fallback)
            if parsed == nil { invalid += 1 }
            if actual == item.expected { modelHits += 1 }
            if kind(fallback) == item.expected { fallbackHits += 1 }
            print("Task recognition | \(item.name) | expected \(item.expected) | got \(actual)")
        }
        print("Task recognition benchmark | Apple Intelligence + fallback \(modelHits)/\(cases.count) | rules \(fallbackHits)/\(cases.count) | model calls \(modelCalls) | invalid or unavailable \(invalid)")
    }
    #endif
}

private struct BenchmarkCase: Sendable, CustomTestStringConvertible {
    let name: String
    let context: Recognition.Context
    let expected: Outcome
    let fallbackExpected: Outcome?

    var testDescription: String { name }

    init(_ name: String, _ context: Recognition.Context, _ expected: Outcome, fallback: Outcome? = nil) {
        self.name = name
        self.context = context
        self.expected = expected
        fallbackExpected = fallback
    }
}

private enum Outcome: Equatable, Sendable, CustomStringConvertible {
    case create, link(UUID), reply(UUID), conversation

    var description: String {
        switch self {
        case .create: "new"
        case .conversation: "conversation"
        case let .link(id): "link \(Self.title(of: id))"
        case let .reply(id): "reply to \(id)"
        }
    }

    private static func title(of id: UUID) -> String {
        [clipboard, routing, viewer].first { $0.taskID == id }?.title ?? id.uuidString
    }
}

private func kind(_ result: Recognition.Result) -> Outcome {
    switch result {
    case .new: .create
    case let .link(id): .link(id)
    case let .followUp(parent): .reply(parent.messageID)
    case .conversation: .conversation
    }
}

private func candidate(_ title: String, _ excerpt: String) -> Recognition.Candidate {
    .init(taskID: UUID(), title: title, excerpt: excerpt)
}

private let clipboard = candidate("Fix local VM clipboard", "Copy paste stopped working in local VM.")
private let copiedTitleResponse = #"{"action":"new","title":"Fix local VM clipboard","summary":"Restore copy and paste in the VM."}"#
private let routing = candidate("Benchmark Apple Intelligence routing", "Prepare a benchmark and iterate the task assignment prompt.")
private let viewer = candidate("Improve local VM viewer", "Bring the Box layout and controls to the local viewer.")

private let quotedClipboard = GroupChatTaskIndex.Parent(messageID: UUID(), requestID: clipboard.taskID)

private let cases: [BenchmarkCase] = [
    .init("explicit bug fix", .init(message: "@codex-full-2 fix the clipboard regression"), .create, fallback: .create),
    .init("bug report", .init(message: "Regression: copy paste stopped working in local VM"), .create),
    .init("independent parallel task", .init(message: "Prepare a benchmark for Apple Intelligence task assignment",
                                          history: ["User: Fix the clipboard regression in the local VM.",
                                                    "Agent: The clipboard now works in both directions."],
                                          candidates: [clipboard], recentTaskID: clipboard.taskID), .create, fallback: .create),
    .init("specific follow-up after topic switch",
          .init(message: "Submit the clipboard fix to PR and force merge it", candidates: [routing, clipboard],
                recentTaskID: routing.taskID), .link(clipboard.taskID), fallback: .link(clipboard.taskID)),
    .init("explicit quote overrides recency",
          .init(message: "merge it", candidates: [routing, clipboard], quotedParent: quotedClipboard, recentTaskID: routing.taskID),
          .reply(quotedClipboard.messageID), fallback: .reply(quotedClipboard.messageID)),
    .init("ambiguous pronoun", .init(message: "merge it", candidates: [routing, clipboard], recentTaskID: routing.taskID),
          .conversation, fallback: .conversation),
    .init("unambiguous adjacent follow-up", .init(message: "continue", candidates: [routing], recentTaskID: routing.taskID),
          .link(routing.taskID), fallback: .link(routing.taskID)),
    .init("approval of untracked proposal", .init(message: "ok build it",
          history: ["User: How can we recognize tasks in group chat?",
                    "Assistant: Add a Tasks tab with related conversations and assets."],
          candidates: [routing, clipboard], hasUntrackedProposal: true),
          .create, fallback: .conversation),
    .init("subject-specific follow-up with a similar task",
          .init(message: "Verify clipboard copy and paste works in both directions.",
                candidates: [viewer, clipboard], recentTaskID: viewer.taskID), .link(clipboard.taskID), fallback: .link(clipboard.taskID)),
    .init("ordinary acknowledgment", .init(message: "Thanks, looks good", candidates: [routing], recentTaskID: routing.taskID),
          .conversation, fallback: .conversation),
    .init("brainstorming", .init(message: "What could a task tab look like someday?", candidates: [routing]),
          .conversation, fallback: .conversation),
    .init("pasted example", .init(message: "> Please merge it\nThat is an example of an ambiguous message.",
          candidates: [clipboard]), .conversation, fallback: .conversation),
    .init("link to older benchmark", .init(message: "Add three multilingual cases to the routing benchmark",
          candidates: [viewer, clipboard, routing], recentTaskID: viewer.taskID), .link(routing.taskID), fallback: .link(routing.taskID)),
    .init("separate tasks on a shared system", .init(message: "Fix local VM DNS resolution on the VPN",
          candidates: [viewer, clipboard], recentTaskID: clipboard.taskID), .create, fallback: .create),
    .init("references to previous task and unrelated new request",
          .init(message: "Thanks for the clipboard fix. Draft the holiday release notes.",
                candidates: [viewer, clipboard], recentTaskID: clipboard.taskID), .create),
    .init("no target for short message", .init(message: "merge it"), .conversation, fallback: .conversation),
]

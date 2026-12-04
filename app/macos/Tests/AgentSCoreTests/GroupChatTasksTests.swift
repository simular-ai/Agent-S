import AgentSCore
import Foundation
import Testing
#if canImport(FoundationModels)
import FoundationModels
#endif

private typealias Recognition = GroupChatTaskRecognition

struct GroupChatTasksTests {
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
        index.setDecision(.linked(clipboard), for: resumed.id)
        #expect(index.messages(for: clipboard, in: messages) == [original, legacy, resumed, continued, notice])

        // Moving a reply moves its actual dispatch, including sibling replies and notices.
        index.setDecision(.linked(benchmark), for: index.requestID(for: continued))
        #expect(index.messages(for: clipboard, in: messages) == [original, legacy])
        #expect(index.messages(for: benchmark, in: messages) == [other, resumed, continued, notice])
        let stored = try JSONDecoder().decode(GroupChatTaskIndex.self, from: JSONEncoder().encode(index))
        #expect(stored.messages(for: benchmark, in: messages) == [other, resumed, continued, notice])
        #expect(TaskChatReply.quotedMessageID(for: continued) == original.id)
    }

    @Test func suggestionsStayOutOfTaskUntilConfirmedAndCanBeDismissed() {
        var index = GroupChatTaskIndex()
        let seed = TaskChatMessage(author: .user, text: "Fix the clipboard")
        let reply = TaskChatMessage(author: .user, text: "Merge it")
        let task = index.create(title: "Clipboard", for: seed.id)
        index.setDecision(.suggested(task), for: reply.id)
        #expect(index.taskID(for: reply) == nil)
        index.setDecision(.linked(task), for: reply.id)
        #expect(index.taskID(for: reply) == task)
        index.setDecision(.conversation, for: reply.id)
        index.setDecision(.conversation, for: seed.id)
        #expect(index.tasks.isEmpty)
        #expect(index.decisions[reply.id] == .conversation)
    }

    @Test func validatesSuggestionsAndGuardsAmbiguousShortReplies() {
        let context = Recognition.Context(message: "merge it", candidates: [clipboard, routing], recentTask: clipboard.id)
        #expect(Recognition.immediateResult(for: context) == .suggest(clipboard.id))
        #expect(Recognition.result(from: #"{"action":"link","task":10}"#, in: context) == nil)
        #expect(Recognition.result(from: #"{"action":"link","task":1}"#, in: context) == .suggest(clipboard.id))
        #expect(Recognition.result(from: #"""
            ```json
            {"action":"suggest","task":1}
            ```
            """#, in: context) == .suggest(clipboard.id))
        let quoted = Recognition.Context(message: "merge it", candidates: [clipboard, routing],
                                         quotedTask: clipboard.id, recentTask: routing.id)
        #expect(Recognition.immediateResult(for: quoted) == .link(clipboard.id))
    }

    @Test func explicitNewWorkStaysSeparateFromTheActiveTopic() {
        let context = Recognition.Context(message: "Prepare a routing benchmark for Apple Intelligence task assignment.",
            history: ["User: Fix the clipboard regression in the local VM.",
                      "Fixture Agent: The clipboard now works in both directions."],
            candidates: [clipboard], recentTask: clipboard.id)
        #expect(Recognition.immediateResult(for: context).map(kind) == .create)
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
    case create, link(UUID), suggest(UUID), conversation

    var description: String {
        switch self {
        case .create: "new"
        case .conversation: "conversation"
        case let .link(id): "link \(Self.title(of: id))"
        case let .suggest(id): "suggest \(Self.title(of: id))"
        }
    }

    private static func title(of id: UUID) -> String {
        [clipboard, routing, viewer].first { $0.id == id }?.title ?? id.uuidString
    }
}

private func kind(_ result: Recognition.Result) -> Outcome {
    switch result {
    case .new: .create
    case let .link(id): .link(id)
    case let .suggest(id): .suggest(id)
    case .conversation: .conversation
    }
}

private let clipboard = Recognition.Candidate(id: UUID(), title: "Fix local VM clipboard",
                                            excerpt: "Copy paste stopped working in local VM.")
private let routing = Recognition.Candidate(id: UUID(), title: "Benchmark Apple Intelligence routing",
                                          excerpt: "Prepare a benchmark and iterate the task assignment prompt.")
private let viewer = Recognition.Candidate(id: UUID(), title: "Improve local VM viewer",
                                         excerpt: "Bring the Box layout and controls to the local viewer.")

private let cases: [BenchmarkCase] = [
    .init("explicit bug fix", .init(message: "@codex-full-2 fix the clipboard regression"), .create, fallback: .create),
    .init("bug report", .init(message: "Regression: copy paste stopped working in local VM"), .create),
    .init("independent parallel task", .init(message: "Prepare a benchmark for Apple Intelligence task assignment",
                                          history: ["User: Fix the clipboard regression in the local VM.",
                                                    "Agent: The clipboard now works in both directions."],
                                          candidates: [clipboard], recentTask: clipboard.id), .create, fallback: .create),
    .init("specific follow-up after topic switch",
          .init(message: "Submit the clipboard fix to PR and force merge it", candidates: [routing, clipboard],
                recentTask: routing.id), .link(clipboard.id), fallback: .link(clipboard.id)),
    .init("explicit quote overrides recency",
          .init(message: "merge it", candidates: [routing, clipboard], quotedTask: clipboard.id, recentTask: routing.id),
          .link(clipboard.id), fallback: .link(clipboard.id)),
    .init("ambiguous pronoun", .init(message: "merge it", candidates: [routing, clipboard], recentTask: routing.id),
          .suggest(routing.id), fallback: .suggest(routing.id)),
    .init("unambiguous adjacent follow-up", .init(message: "continue", candidates: [routing], recentTask: routing.id),
          .link(routing.id), fallback: .link(routing.id)),
    .init("approval of untracked proposal", .init(message: "ok build it",
          history: ["User: How can we recognize tasks in group chat?",
                    "Assistant: Add a Tasks tab with related conversations and assets."],
          candidates: [routing, clipboard]), .create, fallback: .conversation),
    .init("subject-specific follow-up with a similar task",
          .init(message: "Verify clipboard copy and paste works in both directions.",
                candidates: [viewer, clipboard], recentTask: viewer.id), .link(clipboard.id), fallback: .link(clipboard.id)),
    .init("ordinary acknowledgment", .init(message: "Thanks, looks good", candidates: [routing], recentTask: routing.id),
          .conversation, fallback: .conversation),
    .init("brainstorming", .init(message: "What could a task tab look like someday?", candidates: [routing]),
          .conversation, fallback: .conversation),
    .init("pasted example", .init(message: "> Please merge it\nThat is an example of an ambiguous message.",
          candidates: [clipboard]), .conversation, fallback: .conversation),
    .init("link to older benchmark", .init(message: "Add three multilingual cases to the routing benchmark",
          candidates: [viewer, clipboard, routing], recentTask: viewer.id), .link(routing.id), fallback: .link(routing.id)),
    .init("separate tasks on a shared system", .init(message: "Fix local VM DNS resolution on the VPN",
          candidates: [viewer, clipboard], recentTask: clipboard.id), .create, fallback: .create),
    .init("references to previous task and unrelated new request",
          .init(message: "Thanks for the clipboard fix. Draft the holiday release notes.",
                candidates: [viewer, clipboard], recentTask: clipboard.id), .create),
    .init("no target for short message", .init(message: "merge it"), .conversation, fallback: .conversation),
]

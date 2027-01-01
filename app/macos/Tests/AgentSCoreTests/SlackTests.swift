import AgentSCore
import Foundation
import Testing

/// Answers each call from a script, so nothing here touches the network.
private actor ScriptedSlack: SlackTransport {
    private var queued: [String: [String]] = [:]
    private var recorded: [SlackRequest] = []

    func queue(_ method: String, _ json: String) {
        queued[method, default: []].append(json)
    }

    func calls(_ method: String? = nil) -> [SlackRequest] {
        method.map { name in recorded.filter { $0.method == name } } ?? recorded
    }

    func data(for call: SlackRequest, token: String) async throws -> Data {
        recorded.append(call)
        guard let scripted = queued[call.method]?.isEmpty == false ? queued[call.method]!.removeFirst() : nil else {
            throw SlackAPIError(code: "nothing_scripted")
        }
        return Data(scripted.utf8)
    }
}

private func temporaryInbox() -> SlackInbox {
    SlackInbox(directory: FileManager.default.temporaryDirectory
        .appendingPathComponent("agent-s-slack-\(UUID().uuidString)"))
}

private let history = """
{"ok": true, "messages": [
  {"type": "message", "ts": "1735689660.000200", "user": "U2", "text": "on my way\\nlanding in 10"},
  {"type": "message", "subtype": "channel_join", "ts": "1735689605.000100", "user": "U3", "text": "<@U3> has joined the channel"},
  {"type": "message", "ts": "1735689600.000100", "user": "U1", "text": "standup moved to 10:00"},
  {"type": "message", "subtype": "file_share", "ts": "1735689700.000100", "user": "U1", "text": ""},
  {"type": "message", "subtype": "message_changed", "ts": "1735689710.000100", "text": ""}
]}
"""

struct SlackAPITests {
    @Test func formBodyIsSortedAndEscapesPlus() {
        let body = String(decoding: SlackAPI.formBody(["text": "a+b c", "channel": "C1"]), as: UTF8.self)
        #expect(body == "channel=C1&text=a%2Bb%20c")
    }

    @Test func requestRejectsAMethodThatIsNotAMethodName() {
        #expect(SlackAPI.request(SlackRequest(method: "conversations.history"), token: "x")?.url?.absoluteString
                == "https://slack.com/api/conversations.history")
        #expect(SlackAPI.request(SlackRequest(method: "../../oauth/authorize"), token: "x") == nil)
        #expect(SlackAPI.request(SlackRequest(method: ""), token: "x") == nil)
    }

    @Test func historyDropsJoinsKeepsPlaceholdersAndSortsByTime() throws {
        let messages = try SlackAPI.messages(from: Data(history.utf8), channel: "C1")
        #expect(messages.count == 3)
        #expect(messages.map(\.ts) == ["1735689600.000100", "1735689660.000200", "1735689700.000100"])
        #expect(messages[1].text == "on my way\nlanding in 10")
        #expect(messages[1].display == "U2: on my way landing in 10")
        #expect(messages[2].text == "[shared a file]")
    }

    @Test func aFailedCallSurfacesSlacksOwnError() {
        let data = Data(#"{"ok": false, "error": "invalid_auth"}"#.utf8)
        do {
            _ = try SlackAPI.messages(from: data, channel: "C1")
            Issue.record("A failed call must throw")
        } catch let error as SlackAPIError {
            #expect(error.code == "invalid_auth")
            #expect(error.needsReconnect)
        } catch {
            Issue.record("Wrong error type: \(error)")
        }
        #expect(SlackAPIError(code: "ratelimited").needsReconnect == false)
    }

    @Test func aMissingScopeResponseIdentifiesPermissionsToAdd() {
        let withGrantedScopes = Data(#"{"ok":false,"error":"missing_scope","needed":"groups:read","provided":"channels:read, channels:history,chat:write,other:read"}"#.utf8)
        #expect(throws: SlackAPIError(code: "missing_scope", missingUserScopes: ["groups:read", "groups:history"])) {
            try SlackAPI.check(withGrantedScopes)
        }
        let withRequiredScopesOnly = Data(#"{"ok":false,"error":"missing_scope","needed":"groups:read,other:read"}"#.utf8)
        #expect(throws: SlackAPIError(code: "missing_scope", missingUserScopes: ["groups:read"])) {
            try SlackAPI.check(withRequiredScopesOnly)
        }
        let withoutDetails = Data(#"{"ok":false,"error":"missing_scope"}"#.utf8)
        #expect(throws: SlackAPIError(code: "missing_scope")) {
            try SlackAPI.check(withoutDetails)
        }
    }

    @Test func channelsKeepOnlyTheOnesTheUserIsIn() throws {
        let data = Data("""
        {"ok": true, "channels": [
          {"id": "C2", "name": "random", "is_member": true},
          {"id": "C1", "name": "general", "is_member": true, "is_private": false},
          {"id": "C3", "name": "board-only", "is_member": false, "is_private": true}
        ]}
        """.utf8)
        let channels = try SlackAPI.channels(from: data)
        #expect(channels.map(\.id) == ["C1", "C2"])
        #expect(channels.first?.label == "#general")
    }

    @Test func postedMessageComesBackFromTheEnvelopeOrTheEcho() throws {
        let envelope = Data(#"{"ok": true, "ts": "1735689800.000100", "message": {"ts": "1735689800.000100", "user": "U9", "text": "hi"}}"#.utf8)
        #expect(try SlackAPI.posted(from: envelope, channel: "C1", text: "hi").user == "U9")
        let bare = Data(#"{"ok": true, "ts": "1735689800.000100"}"#.utf8)
        let fallback = try SlackAPI.posted(from: bare, channel: "C1", text: "hi")
        #expect(fallback.ts == "1735689800.000100")
        #expect(fallback.display == "you: hi")
    }

    @Test func aMissingTokenFailsBeforeAnyCall() async {
        let transport = ScriptedSlack()
        let client = SlackClient(token: { nil }, transport: transport)
        await #expect(throws: SlackAPIError(code: "missing_token")) {
            _ = try await client.history(channel: "C1", oldest: nil)
        }
        #expect(await transport.calls().isEmpty)
    }

    @Test func postsCannotExpandSlackMentionsOrUnfurlLinks() async throws {
        let transport = ScriptedSlack()
        await transport.queue("chat.postMessage", #"{"ok": true, "ts": "1735689800.000100"}"#)
        let client = SlackClient(token: { "synthetic" }, transport: transport)
        _ = try await client.post(channel: "C1", text: "<!channel> & https://example.org", threadTS: "1735689700.000100")
        let form = await transport.calls("chat.postMessage").first?.parameters
        #expect(form?["text"] == "&lt;!channel&gt; &amp; https://example.org")
        #expect(form?["thread_ts"] == "1735689700.000100")
        #expect(form?["mrkdwn"] == "false")
        #expect(form?["unfurl_links"] == "false")
    }

    @Test func historySendsTheCursorAndTheChannel() async throws {
        let transport = ScriptedSlack()
        await transport.queue("conversations.history", #"{"ok": true, "messages": []}"#)
        let client = SlackClient(token: { "t0ken" }, transport: transport)
        _ = try await client.history(channel: "C1", oldest: "1735689600.000100")
        #expect(await transport.calls("conversations.history").first?.parameters
                == ["channel": "C1", "limit": "50", "oldest": "1735689600.000100"])
    }
}

struct SlackUserLookupTests {
    @Test func theClientPagesThroughUsersSoACardCanShowNames() async throws {
        let scripted = ScriptedSlack()
        await scripted.queue("users.list", """
        {"ok": true, "members": [{"id": "U1", "name": "ana", "profile": {"display_name": "Ana"}}],
         "response_metadata": {"next_cursor": "next"}}
        """)
        await scripted.queue("users.list", """
        {"ok": true, "members": [{"id": "U2", "name": "bo", "profile": {"display_name": "Bo"}}]}
        """)
        let client = SlackClient(token: { "xoxp-test" }, transport: scripted)
        let users = try await client.users()
        #expect(users.map(\.label) == ["Ana", "Bo"])
        #expect(await scripted.calls("users.list").map { $0.parameters["cursor"] } == [nil, "next"])
    }

    @Test func aTokenWithoutUsersReadSaysWhichScopeIsMissing() {
        let reply = #"{"ok": false, "error": "missing_scope", "needed": "users:read", "provided": "channels:read,chat:write"}"#
        #expect(throws: SlackAPIError(code: "missing_scope", missingUserScopes: ["users:read"])) {
            try SlackAPI.users(from: Data(reply.utf8))
        }
    }
}

struct SlackInboxTests {
    @Test func theSameMessageIsStoredOnceAndMovesTheCursor() async throws {
        let inbox = temporaryInbox()
        let messages = try SlackAPI.messages(from: Data(history.utf8), channel: "C1")
        try await inbox.track(SlackChannel(id: "C1", name: "general"))
        let now = Date(timeIntervalSince1970: 1_735_689_700)
        #expect(try await inbox.append(messages, now: now) == 3)
        #expect(try await inbox.append(messages, now: now) == 0)
        #expect(await inbox.cursor(for: "C1") == "1735689700.000100")
        #expect(await inbox.recent(limit: 10).map(\.ts) == messages.map(\.ts))
        #expect(await inbox.summary() == SlackInbox.Summary(channels: 1, messages: 3, newest: "1735689700.000100"))
    }

    @Test func aTranscriptSurvivesARestart() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("agent-s-slack-\(UUID().uuidString)")
        let first = SlackInbox(directory: directory)
        try await first.track(SlackChannel(id: "C1", name: "general"))
        try await first.append([SlackMessage(channel: "C1", ts: "1735689600.000100", user: "U1",
                                             author: "Ana", text: "hello")],
                               now: Date(timeIntervalSince1970: 1_735_689_000))
        let second = SlackInbox(directory: directory)
        #expect(await second.recent(limit: 10).map(\.text) == ["hello"])
        #expect(await second.cursor(for: "C1") == "1735689600.000100")
        #expect(await second.tracked().map(\.label) == ["#general"])
    }

    @Test func oldMessagesArePrunedAndTheFileShrinksWithThem() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("agent-s-slack-\(UUID().uuidString)")
        let inbox = SlackInbox(directory: directory, retention: 60 * 60)
        try await inbox.track(SlackChannel(id: "C1", name: "general"))
        let old = Date(timeIntervalSince1970: 1_735_670_000)  // 2025-01-01 ~ 30 days earlier
        try await inbox.append([SlackMessage(channel: "C1", ts: "1735670000.000100", user: "U1",
                                             author: "Ana", text: "old"),
                                SlackMessage(channel: "C1", ts: "1735690000.000100", user: "U1",
                                             author: "Ana", text: "new")], now: old)
        #expect(await inbox.recent(limit: 10).count == 2)
        #expect(try await inbox.prune(now: old.addingTimeInterval(2 * 60 * 60)) == 1)
        #expect(await inbox.recent(limit: 10).map(\.text) == ["new"])
        #expect(try String(contentsOf: inbox.transcriptURL, encoding: .utf8).split(separator: "\n").count == 1)
    }

    @Test func aMessagePastTheRetentionWindowIsRefused() async throws {
        let inbox = temporaryInbox()
        try await inbox.track(SlackChannel(id: "C1", name: "general"))
        let message = SlackMessage(channel: "C1", ts: "1735689600.000100", user: "U1",
                                   author: "Ana", text: "2025")
        #expect(try await inbox.append([message], now: Date(timeIntervalSince1970: 1_735_689_000)) == 1)
        #expect(try await inbox.append([SlackMessage(channel: "C1", ts: "1730000000.000100", user: "U1",
                                                     author: "Ana", text: "2024")],
                                       now: Date(timeIntervalSince1970: 1_735_689_000)) == 0)
        #expect(await inbox.recent(limit: 10).map(\.text) == ["2025"])
    }

    @Test func theDigestIsStableANameAndAStampPerMessage() async throws {
        let inbox = temporaryInbox()
        try await inbox.track(SlackChannel(id: "C1", name: "general"))
        try await inbox.track(SlackChannel(id: "C2", name: "random"))
        try await inbox.append([
            SlackMessage(channel: "C1", ts: "1735689600.000100", user: "U1", author: "Ana", text: "standup moved to 10:00"),
            SlackMessage(channel: "C1", ts: "1735689660.000100", user: "U2", author: "Bo", text: "on my way",
                         threadTS: "1735689600.000100"),
        ], now: Date(timeIntervalSince1970: 1_735_689_000))
        let digest = await inbox.digest()
        #expect(digest == """
        Slack context — 2 messages in 2 channels, newest 2025-01-01 00:01 UTC.

        #general (C1)
          2025-01-01 00:00 Ana: standup moved to 10:00
          2025-01-01 00:01 ↳ Bo: on my way

        #random (C2) — nothing synced yet
        """)
        #expect(await temporaryInbox().digest() == "No Slack channels are connected yet.")
    }

    @Test func aChannelCanBeDroppedAndItsMessagesGoWithIt() async throws {
        let inbox = temporaryInbox()
        try await inbox.track(SlackChannel(id: "C1", name: "general"))
        try await inbox.append([SlackMessage(channel: "C1", ts: "1735689600.000100", user: "U1",
                                             author: "Ana", text: "hello")],
                               now: Date(timeIntervalSince1970: 1_735_689_000))
        try await inbox.untrack("C1")
        #expect(await inbox.recent(limit: 10).isEmpty)
        #expect(await inbox.tracked().isEmpty)
        #expect(try await inbox.append([SlackMessage(channel: "C1", ts: "1735689600.000100",
                                                     user: nil, author: nil, text: "late sync")],
                                       now: Date(timeIntervalSince1970: 1_735_689_000)) == 0)
        try await inbox.track(SlackChannel(id: "C1", name: "general"))
        #expect(try await inbox.append([SlackMessage(channel: "C1", ts: "1735689600.000100",
                                                     user: nil, author: nil, text: "followed again")],
                                       now: Date(timeIntervalSince1970: 1_735_689_000)) == 1)
    }

    @Test func bulkFollowingPreservesCursorsAndBulkUnfollowingOnlyRemovesSelectedChannels() async throws {
        let inbox = temporaryInbox()
        let general = SlackChannel(id: "C1", name: "general")
        let product = SlackChannel(id: "C2", name: "product")
        let productDesign = SlackChannel(id: "C3", name: "product-design")
        let timestamp = "1735689600.000100"
        let now = Date(timeIntervalSince1970: 1_735_689_000)

        try await inbox.track([general, product])
        try await inbox.append([general, product].map {
            SlackMessage(channel: $0.id, ts: timestamp, user: nil, author: nil, text: $0.name)
        }, now: now)
        try await inbox.track([product, productDesign])
        #expect(await inbox.cursor(for: product.id) == timestamp)
        try await inbox.append([SlackMessage(channel: productDesign.id, ts: timestamp, user: nil,
                                             author: nil, text: productDesign.name)], now: now)

        let directory = inbox.channelsURL.deletingLastPathComponent()
        let followed = SlackInbox(directory: directory)
        #expect(Set(await followed.tracked().map(\.id)) == [general.id, product.id, productDesign.id])
        try await followed.untrack([product.id, productDesign.id])
        let reloaded = SlackInbox(directory: directory)
        #expect(await reloaded.tracked().map(\.id) == [general.id])
        #expect(await reloaded.recent().map(\.channel) == [general.id])
        #expect(await reloaded.cursor(for: general.id) == timestamp)
    }
}

struct SlackSyncTests {
    @Test func aTickStoresWhatIsNewAndTheNextOneAsksForIt() async throws {
        let transport = ScriptedSlack()
        let inbox = temporaryInbox()
        try await inbox.track(SlackChannel(id: "C1", name: "general"))
        try await inbox.track(SlackChannel(id: "C2", name: "random"))
        await transport.queue("conversations.history", history)
        await transport.queue("conversations.history", #"{"ok": true, "messages": []}"#)
        await transport.queue("conversations.history", #"{"ok": true, "messages": []}"#)
        await transport.queue("conversations.history", #"{"ok": true, "messages": []}"#)
        let sync = SlackSync(client: SlackClient(token: { "t0ken" }, transport: transport), inbox: inbox)

        let first = await sync.tick(now: Date(timeIntervalSince1970: 1_735_689_700))
        #expect(first.channels == 2)
        #expect(first.added == 3)
        #expect(first.errors.isEmpty)

        let second = await sync.tick(now: Date(timeIntervalSince1970: 1_735_689_800))
        #expect(second.added == 0)
        let asked = await transport.calls("conversations.history").map { $0.parameters["channel"] }
        #expect(asked == ["C1", "C2", "C1", "C2"])
        let general = await transport.calls("conversations.history").filter { $0.parameters["channel"] == "C1" }
        #expect(general.last?.parameters["oldest"] == "1735689700.000100")
    }

    @Test func aPartialHistoryFetchKeepsTheCursorUntilTheMissingPageArrives() async throws {
        let transport = ScriptedSlack()
        let inbox = temporaryInbox()
        let now = Date(timeIntervalSince1970: 1_735_689_800)
        try await inbox.track(SlackChannel(id: "C1", name: "general"))
        try await inbox.append([SlackMessage(channel: "C1", ts: "1735689600.000100", user: nil,
                                             author: nil, text: "saved")], now: now)
        let newestPage = """
        {"ok": true, "response_metadata": {"next_cursor": "second_page"}, "messages": [
          {"ts": "1735689700.000100", "text": "newest"}
        ]}
        """
        await transport.queue("conversations.history", newestPage)
        await transport.queue("conversations.history", #"{"ok": false, "error": "ratelimited"}"#)
        let sync = SlackSync(client: SlackClient(token: { "synthetic" }, transport: transport), inbox: inbox)
        #expect(await sync.tick(now: now).errors == ["C1": "ratelimited"])
        #expect(await inbox.cursor(for: "C1") == "1735689600.000100")
        await transport.queue("conversations.history", """
        {"ok": true, "messages": [{"ts": "1735689650.000100", "text": "in between"}]}
        """)
        #expect(await sync.tick(now: now).added == 2)
        #expect(await inbox.cursor(for: "C1") == "1735689700.000100")
        #expect(await inbox.recent().map(\.text) == ["saved", "in between", "newest"])
        let calls = await transport.calls("conversations.history")
        #expect(calls.allSatisfy { $0.parameters["oldest"] == "1735689600.000100" })
        #expect(calls.map { $0.parameters["cursor"] } == [nil, "second_page", "second_page"])
    }

    @Test func oneBrokenChannelDoesNotCostTheOthers() async {
        let transport = ScriptedSlack()
        let inbox = temporaryInbox()
        _ = try? await inbox.track(SlackChannel(id: "C1", name: "general"))
        _ = try? await inbox.track(SlackChannel(id: "C2", name: "random"))
        await transport.queue("conversations.history", #"{"ok": false, "error": "not_in_channel"}"#)
        await transport.queue("conversations.history", history)
        let sync = SlackSync(client: SlackClient(token: { "t0ken" }, transport: transport), inbox: inbox)
        let tick = await sync.tick(now: Date(timeIntervalSince1970: 1_735_689_700))
        #expect(tick.added == 3)
        #expect(tick.errors == ["C1": "not_in_channel"])
        #expect(await inbox.tracked().map(\.id) == ["C2"])
        #expect(tick.needsReconnect == false)
    }

    @Test func anExpiredTokenIsReportedAsAReconnect() async {
        let transport = ScriptedSlack()
        let inbox = temporaryInbox()
        _ = try? await inbox.track(SlackChannel(id: "C1", name: "general"))
        let sync = SlackSync(client: SlackClient(token: { "" }, transport: transport), inbox: inbox)
        let tick = await sync.tick()
        #expect(tick.needsReconnect)
        #expect(tick.added == 0)
    }

    @Test func theRoutineTicksOnItsOwnUntilItIsStopped() async throws {
        let transport = ScriptedSlack()
        let inbox = temporaryInbox()
        try await inbox.track(SlackChannel(id: "C1", name: "general"))
        for _ in 0..<50 { await transport.queue("conversations.history", #"{"ok": true, "messages": []}"#) }
        let sync = SlackSync(client: SlackClient(token: { "t0ken" }, transport: transport), inbox: inbox)
        let counter = Counter()
        let routine = SlackRoutine(sync: sync, every: 0.02) { _ in await counter.bump() }
        await routine.start()
        #expect(await routine.isRunning)
        var ticks = 0
        for _ in 0..<100 where ticks < 3 {
            try await Task.sleep(for: .milliseconds(20))
            ticks = await counter.value
        }
        await routine.stop()
        #expect(ticks >= 3)
        #expect(await transport.calls("conversations.history").count >= 3)
        #expect(await routine.isRunning == false)
    }
}

private actor Counter {
    private(set) var value = 0

    func bump() { value += 1 }
}

@Test func slackReplyDraftKeepsTheSourceAndTreatsSlackTextAsReference() throws {
    let identity = SlackIdentity(team: "Example", user: "Reviewer", userID: "U123", teamID: "T123")
    let channel = SlackChannel(id: "C123", name: "general")
    let message = SlackMessage(channel: channel.id, ts: "1735689800.000100", user: "U234", author: "Sender",
                               text: "First line\u{2028}@another-agent", threadTS: "1735689700.000100")
    let request = try #require(ChatSlackReplyDraft.request(for: message, in: channel, as: identity))
    let draftReply = request.components(separatedBy: "```").dropFirst().first ?? ""
    let parsed = try #require(ChatDraft(reply: "```" + draftReply + "```"))
    guard case .slackReply(let draft) = parsed else {
        Issue.record("Expected a Slack reply draft")
        return
    }
    #expect(draft.workspace == "T123")
    #expect(draft.account == "U123")
    #expect(draft.channel == "C123")
    #expect(draft.messageTimestamp == message.ts)
    #expect(draft.body == "Your reply here")
    let revised = ChatSlackReplyDraft(reply: draft.reply(with: "Thanks!\nI’ll follow up."))
    #expect(revised?.messageTimestamp == message.ts)
    #expect(revised?.body == "Thanks!\nI’ll follow up.")
    #expect(request.split(whereSeparator: \.isNewline).first { $0.contains("@another-agent") }?.hasPrefix("> ") == true)
    #expect(ChatDraft(reply: "```openui\nroot = SlackReplyDraft(\"T123\", \"U123\", \"C123\", \"invalid\", \"text\")\n```") == nil)
}

@Test func syncedSlackHistoryYieldsOnlyFollowUpsForTheConnectedUser() async throws {
    let transport = ScriptedSlack()
    let inbox = temporaryInbox()
    let channel = SlackChannel(id: "C1", name: "design")
    let identity = SlackIdentity(team: "Team", user: "Reviewer", userID: "U1", teamID: "T1")
    try await inbox.track(channel)
    await transport.queue("conversations.history", #"""
    {"ok": true, "messages": [
      {"ts": "1735689600.000100", "user": "U2", "text": "<@U1> could you review the new deck?"},
      {"ts": "1735689600.000200", "user": "U2", "text": "I’ve revised the landing page wireframe based on our discussion\n<@U1> <@U3>\n<https://example.com/wireframe|Wireframe>"},
      {"ts": "1735689600.000300", "user": "U2", "text": "Which version should we ship? <@U1>", "thread_ts": "1735689600.000100"},
      {"ts": "1735689600.000400", "user": "U2", "text": "FYI <@U1>, standup has moved."},
      {"ts": "1735689600.000500", "user": "U2", "text": "I’ll review your draft <@U1>."},
      {"ts": "1735689600.000600", "user": "U1", "text": "<@U1> please review this."},
      {"ts": "1735689600.000700", "user": "U2", "text": "<@U10> please review my draft."},
      {"ts": "1735689600.000800", "user": "U2", "text": "<@U3> please review. Adding <@U1> for visibility."},
      {"ts": "1735689600.000900", "user": "U2", "text": "> <@U1> please review the draft"},
      {"ts": "1735689600.001000", "user": "B1", "bot_id": "B2", "text": "Please review the draft <@U1>."}
    ]}
    """#)
    let sync = SlackSync(client: SlackClient(token: { "test" }, transport: transport), inbox: inbox)
    let tick = await sync.tick(now: Date(timeIntervalSince1970: 1_735_689_700))
    #expect(tick.added == 10)

    let suggestions = await inbox.actionItemSuggestions(as: identity, excluding: [])
    #expect(suggestions.map(\.title) == ["Answer: Which version should we ship?",
                                        "Review the landing page wireframe", "Review the new deck"])
    let reply = try #require(suggestions.first)
    #expect(reply.state == .pending)
    #expect(reply.proposedAction.isEmpty)
    #expect(reply.slackThread == .init(workspace: "T1", user: "U1", channel: "C1", thread: "1735689600.000100"))
    #expect(reply.sources.first?.quote == "Which version should we ship? <@U1>")
    #expect(reply.sources.first?.url == ActionItem.slackURL(workspace: "T1", channel: "C1",
                                                           timestamp: "1735689600.000300", thread: "1735689600.000100"))
    #expect(await inbox.actionItemSuggestions(as: identity, excluding: ["C1"]).isEmpty)
}

@Test func slackAttentionRefreshesRepliesAndReactionsWithoutNewChannelMessages() async throws {
    let transport = ScriptedSlack()
    let inbox = temporaryInbox()
    let identity = SlackIdentity(team: "Team", user: "Reviewer", userID: "U1", teamID: "T1")
    try await inbox.track(SlackChannel(id: "C1", name: "design"))
    let root = #"{"ts":"1735689600.000100","user":"U2","text":"<@U1> please check the deck."}"#
    let reaction = #"{"ts":"1735689600.000300","user":"U2","text":"<@U1> please check the specs.","reactions":[{"name":"eyes","users":["U1"]}]}"#
    let reactionRemoved = #"{"ts":"1735689600.000300","user":"U2","text":"<@U1> please check the specs.","reactions":[{"name":"eyes","users":["U3"]}]}"#
    let followUp = #"{"ts":"1735689600.000900","thread_ts":"1735689600.000100","user":"U2","text":"<@U1> please check the revised deck."}"#
    let otherReply = #"{"ts":"1735689600.000400","thread_ts":"1735689600.000100","user":"U3","text":"I have it."}"#
    let ownReply = #"{"ts":"1735689600.000500","thread_ts":"1735689600.000100","user":"U1","text":"Reviewed."}"#
    func page(_ messages: String, cursor: String = "") -> String {
        #"{"ok":true,"messages":[\#(messages)],"response_metadata":{"next_cursor":"\#(cursor)"}}"#
    }
    await transport.queue("conversations.history", page([root, reaction, followUp].joined(separator: ",")))
    await transport.queue("conversations.replies", page([root, otherReply, followUp].joined(separator: ",")))
    await transport.queue("conversations.replies", page(reaction))
    let sync = SlackSync(client: SlackClient(token: { "test" }, transport: transport), inbox: inbox, userID: identity.userID)
    let now = Date(timeIntervalSince1970: 1_735_689_700)
    _ = await sync.tick(now: now)
    #expect(await inbox.attention(as: identity, excluding: []).suggestions.map(\.title) ==
            ["Check the revised deck", "Check the deck"])

    await transport.queue("conversations.history", page(""))
    await transport.queue("conversations.replies", page(root, cursor: "next"))
    await transport.queue("conversations.replies", page([otherReply, ownReply, followUp].joined(separator: ",")))
    await transport.queue("conversations.replies", page(reactionRemoved))
    #expect(await sync.tick(now: now.addingTimeInterval(60)).added == 1)
    let reopened = SlackInbox(directory: inbox.transcriptURL.deletingLastPathComponent())
    let attention = await reopened.attention(as: identity, excluding: [])
    #expect(attention.suggestions.map(\.title) == ["Check the revised deck", "Check the specs"])
    #expect(attention.addressedPaths == ["/archives/C1/p1735689600000100", "/archives/C1/p1735689600000400"])
    #expect(attention.repliedMessageIDs == ["C1|1735689600.000100", "C1|1735689600.000400"])
    #expect(await transport.calls("conversations.replies").contains { $0.parameters["cursor"] == "next" })

    try await reopened.recordReply(channel: "C1", thread: "1735689600.000100", timestamp: "1735689601.000100")
    #expect(await reopened.attention(as: identity, excluding: []).suggestions.map(\.title) == ["Check the specs"])
    #expect(await reopened.cursor(for: "C1") == "1735689600.000900")
}

@Test func slackPeopleCacheUpgradesLegacyNamesAndPersistsProfilePhotos() async throws {
    let inbox = temporaryInbox()
    try FileManager.default.createDirectory(at: inbox.peopleURL.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data(#"{"U1":"Ana (old)","U2":"Former member"}"#.utf8).write(to: inbox.peopleURL)
    #expect(await inbox.knownNames()["U1"] == "Ana (old)")
    let data = Data(#"""
    {"ok":true,"members":[
      {"id":"U1","name":"ana","profile":{"display_name":"Ana","image_48":"https://avatars.slack-edge.com/ana.png","image_72":"https://avatars.slack-edge.com/large.png"}},
      {"id":"U3","name":"bo","profile":{"image_48":"http://example.com/insecure.png","image_72":"https://avatars.slack-edge.com/bo.png"}}
    ]}
    """#.utf8)
    try await inbox.recordPeople(SlackAPI.users(from: data))
    let reopened = SlackInbox(directory: inbox.peopleURL.deletingLastPathComponent())
    #expect(await reopened.knownNames() == ["U1": "Ana", "U2": "Former member", "U3": "bo"])
    #expect(await reopened.knownAvatars().mapValues(\.absoluteString) == [
        "U1": "https://avatars.slack-edge.com/ana.png", "U3": "https://avatars.slack-edge.com/bo.png"
    ])
}

@Test func slackSyncAddsThreadRepliesToLatestWithoutSkippingChannelPosts() async throws {
    let transport = ScriptedSlack()
    let inbox = temporaryInbox()
    let channel = SlackChannel(id: "C1", name: "design")
    let identity = SlackIdentity(team: "Example", user: "Reviewer", userID: "U1", teamID: "T1")
    let now = Date(timeIntervalSince1970: 1_735_689_700)
    try await inbox.track(channel)
    let before = #"{"ts":"1735689600.000100","user":"U2","text":"Earlier channel post"}"#
    let root = #"{"ts":"1735689600.000200","user":"U2","text":"Design update"}"#
    let after = #"{"ts":"1735689600.000300","user":"U2","text":"Later channel post"}"#
    let reply = #"{"ts":"1735689600.000400","thread_ts":"1735689600.000200","user":"U3","text":"The layout changed"}"#
    func page(_ messages: String, cursor: String = "") -> String {
        #"{"ok":true,"messages":[\#(messages)],"response_metadata":{"next_cursor":"\#(cursor)"}}"#
    }
    await transport.queue("conversations.history", page([before, root].joined(separator: ",")))
    await transport.queue("conversations.replies", page(root, cursor: "next"))
    await transport.queue("conversations.replies", #"{"ok":false,"error":"ratelimited"}"#)
    let client = SlackClient(token: { "synthetic" }, transport: transport)
    let sync = SlackSync(client: client, inbox: inbox, userID: identity.userID)
    #expect(await sync.tick(now: now).added == 2)
    await transport.queue("conversations.history", page(""))
    await transport.queue("conversations.replies", page(reply))
    await transport.queue("conversations.replies", page(before))
    #expect(await sync.tick(now: now.addingTimeInterval(60)).added == 1)

    let reopened = SlackInbox(directory: inbox.transcriptURL.deletingLastPathComponent())
    #expect(await reopened.recent(limit: 1).first?.text == "The layout changed")
    #expect(await reopened.cursor(for: channel.id) == "1735689600.000200")
    let resumed = SlackSync(client: client, inbox: reopened, userID: identity.userID)
    await transport.queue("conversations.history", page([after, reply].joined(separator: ",")))
    #expect(await resumed.tick(now: now.addingTimeInterval(120)).added == 1)
    let historyCalls = await transport.calls("conversations.history")
    #expect(historyCalls.last?.parameters["oldest"] == "1735689600.000200")
    #expect(await reopened.cursor(for: channel.id) == "1735689600.000400")

    let target = try #require(await reopened.message(channel: channel.id, ts: "1735689600.000200"))
    let context = try #require(await reopened.context(around: target))
    #expect(context.thread.map(\.text) == ["Design update", "The layout changed"])
    #expect(context.nearby.map(\.text) == ["Earlier channel post", "Later channel post"])
    #expect(await reopened.attention(as: identity, excluding: []).repliedMessageIDs.isEmpty)

    let prompt = try #require(ChatSlackReplyDraft.request(for: target, in: channel, as: identity, context: context))
    #expect(prompt.contains("> \"U3\": \"The layout changed\""))
    #expect(prompt.contains("> \"U2\": \"Earlier channel post\""))
    #expect(prompt.contains("> \"U2\": \"Later channel post\""))
    #expect(await transport.calls("conversations.replies").prefix(3).map { $0.parameters["cursor"] } == [nil, "next", "next"])
}

@Test func slackReplyReceiptMarksTheOriginalWithoutAdvancingTheChannelCursor() async throws {
    let inbox = temporaryInbox()
    let channel = SlackChannel(id: "C1", name: "design")
    let identity = SlackIdentity(team: "Example", user: "Reviewer", userID: "U1", teamID: "T1")
    try await inbox.track(channel)
    let root = String(format: "%.6f", Date.now.addingTimeInterval(-10).timeIntervalSince1970)
    let reply = String(format: "%.6f", Date.now.timeIntervalSince1970)
    try await inbox.append([SlackMessage(channel: channel.id, ts: root, user: "U2", author: nil,
                                         text: "The original post")])
    let sent = SlackMessage(channel: channel.id, ts: reply, user: nil, author: nil, text: "Thanks")
    try await inbox.recordPostedReply(sent.asReply(to: root, by: identity.userID))
    let reopened = SlackInbox(directory: inbox.transcriptURL.deletingLastPathComponent())
    #expect(await reopened.attention(as: identity, excluding: []).repliedMessageIDs == ["C1|\(root)"])
    #expect(await reopened.recent(limit: 1).first?.threadRoot == root)
    #expect(await reopened.cursor(for: channel.id) == root)
}

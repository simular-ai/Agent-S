import Foundation
import Testing
import AgentSCore
@testable import AgentS

@MainActor
struct TaskChatsTests {
    private let agent = AgentConfig(name: "Test agent", privacy: .thisMac, harness: .codex,
                                    provider: .codexAccount, ollamaModel: "", openRouterModel: "")

    @Test func generatedFilesRespectComputerAndPreserveDownloads() throws {
        let files = try makeFixture([UUID()])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try FileManager.default.createDirectory(at: files.share, withIntermediateDirectories: true)
        let report = files.share.appendingPathComponent("My report.csv")
        try Data("result".utf8).write(to: report)
        let text = """
        [report](/mnt/sai/My%20report.csv) [again](file:///mnt/sai/My%20report.csv)
        [missing](/mnt/sai/absent.csv) [web](https://example.org/report.csv)
        [folder](/mnt/sai/.) [outside](/mnt/sai/../private.csv)
        """
        try Data().write(to: files.share.deletingLastPathComponent().appendingPathComponent("private.csv"))
        let outputs = GeneratedAttachments.files(in: text) { chats.taskFileURL($0, location: .linuxVM) }
        #expect(outputs == [report.resolvingSymlinksInPath().standardizedFileURL])
        #expect(GeneratedAttachments.files(in: text) { chats.taskFileURL($0, location: .cloud) }.isEmpty)
        let local = GeneratedAttachments.files(in: "[report](\(report.absoluteString))") {
            chats.taskFileURL($0, location: .thisMac)
        }
        #expect(local.map(\.path) == [report.path])
        let saved = try GeneratedAttachments.download(try #require(outputs.first), to: files.share)
        #expect(saved.lastPathComponent != report.lastPathComponent)
        #expect(try Data(contentsOf: saved) == Data("result".utf8))
    }

    @Test(arguments: [false, true])
    func nonAgentMentionsSendAndPreserveTheirText(addressesPeer: Bool) throws {
        let roomID = UUID()
        let peer = AgentConfig(name: "Peer agent", privacy: .thisMac, harness: .deepSeek,
                               provider: .ollama, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([roomID], peers: addressesPeer ? [peer] : [])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let text = addressesPeer ? "@peer-agent ask @alice" : "Ask @alice"

        try #require(chats.send(text, to: roomID))
        #expect(chats.rooms.first?.messages.last?.text == text)
        #expect(chats.sendError(for: roomID) == nil)

        let agents = addressesPeer ? [agent, peer] : [agent]
        chats.advance(agents: agents.map { AgentSession(config: $0) }) { _, _, _ in .started }
        #expect(chats.activeRuns(for: roomID).map(\.member.id) == [addressesPeer ? peer.id : agent.id])
    }

    @Test func computerWorkIsScopedToTheRoomsConfiguredMembersAndComputers() throws {
        let roomID = UUID()
        let files = try makeFixture([roomID])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let room = try #require(chats.rooms.first)

        #expect(room.includesAgent(agent.id, on: .thisMac))
        #expect(!room.includesAgent(agent.id, on: .sandbox))
        #expect(!room.includesAgent(UUID(), on: .thisMac))
    }

    @Test func aGroupWithASandboxMemberOffersTheSandboxFiles() throws {
        let roomID = UUID()
        let sandboxAgent = AgentConfig(name: "Sandbox agent", privacy: .fullyPrivate, harness: .deepSeek,
                                       provider: .ollama, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([roomID], peers: [sandboxAgent])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let room = try #require(chats.rooms.first)

        #expect(room.computers.map(\.id).contains(.sandbox))
        #expect(TaskComputerPanelMode.modes(includingSandbox: room.computers.contains { $0.id == .sandbox })
                == [.computers, .files])
        // A group that only works on this Mac has no files to browse.
        #expect(TaskComputerPanelMode.modes(includingSandbox: false) == [.computers])
        #expect(TaskComputerPanelMode.computers.title == "Computers")
        #expect(TaskComputerPanelMode.files.title == "Files")
    }

    @Test func taskCardsTrackOnlyLiveRunsForTheirRequests() async throws {
        let roomID = UUID()
        let peer = AgentConfig(name: "Peer agent", privacy: .thisMac, harness: .deepSeek,
                               provider: .ollama, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([roomID], peers: [peer])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try #require(chats.send("@test-agent @peer-agent Review the notes", to: roomID))
        let request = try #require(chats.rooms.first?.messages.last)
        let task = try #require(chats.createTask(from: request, title: "Review notes", in: roomID))
        let queuedRoom = try #require(chats.rooms.first)
        #expect(chats.activeTaskRuns(task, in: queuedRoom).isEmpty)

        chats.advance(agents: [AgentSession(config: agent), AgentSession(config: peer)]) { _, _, _ in .started }

        try #require(chats.send("@test-agent Check the build", to: roomID))
        let otherRequest = try #require(chats.rooms.first?.messages.last)
        let otherTask = try #require(chats.createTask(from: otherRequest, title: "Check build", in: roomID))
        let room = try #require(chats.rooms.first)
        let runs = chats.activeTaskRuns(task, in: room)
        #expect(Set(runs.map(\.member.handle)) == ["test-agent", "peer-agent"])
        #expect(chats.activeTaskRuns(otherTask, in: room).isEmpty)

        let finished = try #require(runs.first { $0.member.id == agent.id }?.session)
        finished.onTurnEnded?(finished, true)
        await chats.completionTask?.value
        let updated = try #require(chats.rooms.first)
        #expect(chats.activeTaskRuns(task, in: updated).map(\.member.handle) == ["peer-agent"])
        #expect(chats.activeTaskRuns(otherTask, in: updated).isEmpty)
    }

    @Test func deletingSelectedRoomClearsQueueAndPersistsRemainingRoom() throws {
        let deleted = UUID()
        let remaining = UUID()
        try withRooms([deleted, remaining]) { chats, files in
            chats.select(deleted)
            chats.draft(for: deleted).text = "Unsent draft"
            let attachment = files.root.appendingPathComponent("notes.txt")
            try Data("Notes".utf8).write(to: attachment)
            try #require(chats.send("Review the notes", to: deleted, attachmentURLs: [attachment]))
            try #require(chats.send("Keep this request", to: remaining))
            let request = try #require(chats.rooms.first?.messages.last)
            let task = try #require(chats.createTask(from: request, title: "Review notes", in: deleted))
            #expect(chats.rooms.first?.taskIndex?.tasks.contains { $0.id == task } == true)
            #expect(chats.replyQueue(in: deleted, excluding: []).count == 1)

            try #require(chats.deleteRoom(deleted))

            #expect(chats.selectedID == remaining)
            #expect(chats.replyQueue(in: deleted, excluding: []).count == 0)
            #expect(chats.replyQueue(in: remaining, excluding: []).count == 1)
            #expect(chats.draft(for: deleted).text.isEmpty)
            #expect(chats.send("Try again", to: deleted) == false)
            #expect(FileManager.default.fileExists(atPath: attachment.path))
            let copiedAttachments = ChatAttachments.folder(in: files.root, agentID: deleted)
            #expect(!FileManager.default.fileExists(atPath: copiedAttachments.path))
            let restored = TaskChats(files: files)
            #expect(restored.rooms.map(\.id) == [remaining])
            #expect(restored.rooms.first?.messages.first?.text == "Keep this request")
        }
    }

    @Test func deletingAnotherRoomKeepsSelectionAndDeletingLastRoomClearsIt() throws {
        let first = UUID()
        let selected = UUID()
        try withRooms([first, selected]) { chats, files in
            chats.select(selected)
            try #require(chats.deleteRoom(first))
            #expect(chats.selectedID == selected)
            try #require(chats.deleteRoom(selected))
            #expect(chats.selectedID == nil)
            #expect(TaskChats(files: files).rooms.isEmpty)
        }
    }

    @Test func failedDeletionKeepsRoomAndQueuedWork() throws {
        let id = UUID()
        try withRooms([id]) { chats, files in
            chats.select(id)
            try #require(chats.send("Review the notes", to: id))
            let storage = files.root.appendingPathComponent("task-chats.json")
            try FileManager.default.removeItem(at: storage)
            try FileManager.default.createDirectory(at: storage, withIntermediateDirectories: false)

            #expect(!chats.deleteRoom(id))
            #expect(chats.rooms.map(\.id) == [id])
            #expect(chats.selectedID == id)
            #expect(chats.replyQueue(in: id, excluding: []).count == 1)
            #expect(chats.error != nil)
        }
    }

    @Test func deletingRoomStopsActiveReplyWithoutRestoringHistory() async throws {
        let id = UUID()
        let files = try makeFixture([id])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try #require(chats.send("Review the notes", to: id))
        chats.advance(agents: [AgentSession(config: agent)]) { prompt, session, _ in
            // The hosted task starts on its next main-actor turn. Delete before it launches.
            session.sendWithCodex(prompt, dataFolder: files.root, model: "")
            return .started
        }
        let session = try #require(chats.active(for: id)?.session)
        try #require(session.isRunning)
        try #require(chats.send("Review the follow-up", to: id))
        #expect(chats.replyQueue(in: id, excluding: []).count == 1)

        try #require(chats.deleteRoom(id))

        #expect(session.isStopping || !session.isRunning)
        #expect(chats.activeRun(for: session) == nil)
        #expect(chats.replyQueue(in: id, excluding: []).count == 0)
        let deadline = ContinuousClock.now + .seconds(2)
        while session.isRunning && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        try #require(!session.isRunning)
        await chats.completionTask?.value
        #expect(!chats.hasActiveRuns)
        #expect(chats.rooms.isEmpty)
        #expect(TaskChats(files: files).rooms.isEmpty)
    }

    @Test func completedActivityIsSharedWithAnotherMemberAfterReloadAndDeletedWithTheRoom() async throws {
        let roomID = UUID()
        let otherRoomID = UUID()
        let peer = AgentConfig(name: "Peer agent", privacy: .thisMac, harness: .codex,
                               provider: .codexAccount, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([roomID, otherRoomID], peers: [peer])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try #require(chats.send("@test-agent Review the notes", to: roomID))
        var running: AgentSession?
        chats.advance(agents: [AgentSession(config: agent), AgentSession(config: peer)]) { prompt, session, _ in
            #expect(!prompt.contains("Recent tool activity"))
            running = session
            return .started
        }
        let session = try #require(running)
        session.noticeFromApp("private tool output")
        session.onTurnEnded?(session, true)
        await chats.completionTask?.value

        let reloaded = TaskChats(files: files)
        let room = try #require(reloaded.rooms.first { $0.id == roomID })
        let message = try #require(room.messages.last)
        let folder = files.root.appendingPathComponent("task-chat-runs").appendingPathComponent(roomID.uuidString)
        let data = try Data(contentsOf: folder.appendingPathComponent(message.id.uuidString).appendingPathExtension("json"))
        let record = try JSONDecoder().decode(TaskChatRunRecord.self, from: data)
        #expect(record.memberID == agent.id)
        #expect(record.outcome == .completed)
        #expect(record.steps.map(\.action) == ["Error notice"])
        #expect(!String(decoding: data, as: UTF8.self).contains("private tool output"))

        try #require(reloaded.send("@peer-agent Continue the review", to: roomID))
        try #require(reloaded.send("@peer-agent Review this other request", to: otherRoomID))
        var prompts: [String] = []
        reloaded.advance(agents: [AgentSession(config: agent), AgentSession(config: peer)]) { prompt, session, _ in
            #expect(session.modelCredentialID == peer.id)
            prompts.append(prompt)
            return .wait("Fixture")
        }
        #expect(prompts.count == 2)
        let inRoom = try #require(prompts.first { $0.contains("Continue the review") })
        let outOfRoom = try #require(prompts.first { $0.contains("Review this other request") })
        #expect(inRoom.contains("@test-agent — completed — Error notice (recorded)"))
        #expect(!outOfRoom.contains("Recent tool activity"))
        try #require(reloaded.deleteRoom(roomID))
        #expect(!FileManager.default.fileExists(atPath: folder.path))
    }

    @Test(arguments: [false, true])
    func offlineSandboxReassignsAutomaticRequestsButKeepsDirectMentions(addressed: Bool) throws {
        let id = UUID()
        let sandbox = AgentConfig(name: "Sandbox specialist", privacy: .localVM, harness: .deepSeek,
                                  provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let sameComputer = AgentConfig(name: "Sandbox peer", privacy: .localVM, harness: .codex,
                                       provider: .codexAccount, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([id], peers: [sameComputer, agent], primary: sandbox)
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let text = addressed ? "@sandbox-specialist Review the notes" : "Sandbox specialist, review the notes"
        try #require(chats.send(text, to: id))
        let request = try #require(chats.rooms.first?.messages.first)
        var attempted: [UUID] = []
        var fallbackPrompt: String?
        chats.advance(agents: [sandbox, sameComputer, agent].map { AgentSession(config: $0) }) { prompt, session, _ in
            attempted.append(session.modelCredentialID)
            if session.config.usesLocalComputer { return .sandboxOff }
            fallbackPrompt = prompt
            return .started
        }

        #expect(attempted == (addressed ? [sandbox.id] : [sandbox.id, agent.id]))
        #expect(chats.active(for: id)?.member.id == (addressed ? nil : agent.id))
        #expect(chats.replyQueue(in: id, excluding: []).count == 0)
        let notice = try #require(chats.rooms.first?.messages.last)
        #expect(notice.requestMessageID == request.id)
        #expect(notice.sandboxWasOff == true)
        #expect(notice.text.contains("@test-agent is taking over") == !addressed)
        #expect(notice.numbered(10).sandboxWasOff == true)
        let reloaded = TaskChats(files: files).rooms.first?.messages.first { $0.id == notice.id }
        #expect(reloaded?.sandboxWasOff == true)
        if !addressed {
            #expect(fallbackPrompt?.contains(text) == true)
            #expect(fallbackPrompt?.contains("couldn’t start this request because the sandbox is off") == true)
        }
    }

    @Test func offlineSandboxWithOnlySandboxMembersOffersPowerWithoutRetrying() throws {
        let id = UUID()
        let first = AgentConfig(name: "First sandbox", privacy: .localVM, harness: .deepSeek,
                                provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let second = AgentConfig(name: "Second sandbox", privacy: .localVM, harness: .codex,
                                 provider: .codexAccount, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([id], peers: [second], primary: first)
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try #require(chats.send("First sandbox, review the notes", to: id))
        var attempted: [UUID] = []
        chats.advance(agents: [first, second].map { AgentSession(config: $0) }) { _, session, _ in
            attempted.append(session.modelCredentialID)
            return .sandboxOff
        }

        #expect(attempted == [first.id])
        #expect(chats.rooms.first?.messages.last?.sandboxWasOff == true)
        #expect(chats.replyQueue(in: id, excluding: []).count == 0)
    }

    @Test func launchFailureAndEmptyReplyPassToAThirdMemberOnlyOnce() async throws {
        let id = UUID()
        let peers = ["Second", "Third"].map {
            AgentConfig(name: $0, privacy: .thisMac, harness: .deepSeek,
                        provider: .ollama, ollamaModel: "", openRouterModel: "")
        }
        let files = try makeFixture([id], peers: peers)
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try #require(chats.send("Diagnose the editor freeze", to: id))
        let agents = ([agent] + peers).map { AgentSession(config: $0) }
        var attempts: [UUID] = []
        var active: AgentSession?
        chats.advance(agents: agents) { _, session, _ in
            attempts.append(session.modelCredentialID)
            if attempts.count == 1 { return .unavailable("Computer offline") }
            active = session
            return .started
        }
        let second = try #require(active)
        second.onTurnEnded?(second, true)
        await chats.completionTask?.value
        chats.advance(agents: agents) { _, session, _ in
            attempts.append(session.modelCredentialID)
            return .unavailable("Computer offline")
        }
        #expect(attempts.count == 3)
        #expect(Set(attempts).count == 3)
        #expect(chats.replyQueue(in: id, excluding: []).count == 0)
    }

    @Test func aMemberThatStopsHandsTheRequestToAnotherMember() async throws {
        let id = UUID()
        // A different harness, so the group does not repeat the stop on the same setup.
        let peer = AgentConfig(name: "Peer agent", privacy: .thisMac, harness: .deepSeek,
                               provider: .ollama, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([id], peers: [peer])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try #require(chats.send("are they high priority?", to: id))
        // The group picks the only member it can run, the way it picks the best fit for a request.
        var first: AgentSession?
        chats.advance(agents: [AgentSession(config: agent)]) { _, session, _ in
            first = session
            return .started
        }
        let session = try #require(first)
        #expect(chats.active(for: id)?.member.id == agent.id)

        session.noticeFromApp("Codex stopped: workspace routing discovery timed out")
        session.onTurnEnded?(session, false)
        await chats.completionTask?.value

        // The stop is on the record and the same request waits for another member.
        #expect(chats.rooms.first?.messages.contains { $0.text.contains("couldn’t finish") } == true)
        #expect(chats.replyQueue(in: id, excluding: []).count == 1)

        var takeover: AgentSession?
        var prompt = ""
        chats.advance(agents: [AgentSession(config: agent), AgentSession(config: peer)]) { text, session, _ in
            takeover = session
            prompt = text
            return .started
        }

        #expect(takeover?.modelCredentialID == peer.id)
        #expect(chats.active(for: id)?.member.id == peer.id)
        #expect(chats.rooms.first?.messages.contains {
            $0.author == .notice && $0.text == "Test agent stopped, so @peer-agent is taking over this request."
        } == true)
        #expect(prompt.contains("started this request and stopped before answering"))
        #expect(prompt.contains("workspace routing discovery timed out"))
    }

    @Test func aMemberTheUserAddressedKeepsItsOwnStop() async throws {
        let id = UUID()
        let peer = AgentConfig(name: "Peer agent", privacy: .thisMac, harness: .deepSeek,
                               provider: .ollama, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([id], peers: [peer])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try #require(chats.send("@test-agent Review the notes", to: id))
        var running: AgentSession?
        chats.advance(agents: [AgentSession(config: agent), AgentSession(config: peer)]) { _, session, _ in
            running = session
            return .started
        }
        let session = try #require(running)
        session.noticeFromApp("Codex stopped: workspace routing discovery timed out")
        session.onTurnEnded?(session, false)
        await chats.completionTask?.value

        #expect(chats.replyQueue(in: id, excluding: []).count == 0)
        #expect(chats.rooms.first?.messages.contains { $0.text.contains("is taking over") } == false)
    }

    @Test func aFailureTheUserHasToClearDoesNotMoveTheRequest() async throws {
        let id = UUID()
        let peer = AgentConfig(name: "Peer agent", privacy: .thisMac, harness: .deepSeek,
                               provider: .ollama, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([id], peers: [peer])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try #require(chats.send("are they high priority?", to: id))
        var running: AgentSession?
        chats.advance(agents: [AgentSession(config: agent)]) { _, session, _ in
            running = session
            return .started
        }
        let session = try #require(running)
        // The user has to send the request again, so another member would only repeat the stop.
        session.noticeFromApp("The model route changed. Send the files again to use the new route.")
        session.onTurnEnded?(session, false)
        await chats.completionTask?.value

        #expect(chats.replyQueue(in: id, excluding: []).count == 0)
        #expect(chats.rooms.first?.messages.contains { $0.text.contains("is taking over") } == false)
    }

    @Test func aRunThatEndsLandsUnderRequestsThatArrivedWhileItRan() async throws {
        let id = UUID()
        let files = try makeFixture([id])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try #require(chats.send("Review the notes", to: id))
        var running: AgentSession?
        chats.advance(agents: [AgentSession(config: agent)]) { _, session, _ in
            running = session
            return .started
        }
        let session = try #require(running)
        // A second request arrives while the first member is still working.
        try #require(chats.send("Review the follow-up", to: id))

        session.noticeFromApp("Codex stopped: workspace routing discovery timed out")
        session.onTurnEnded?(session, false)
        await chats.completionTask?.value

        // The end of the run is written under the request that arrived while it was working, so the
        // reader is never pulled up to a line that appeared above the one they were watching.
        let messages = try #require(chats.rooms.first).messages
        #expect(messages.last?.text.contains("couldn’t finish") == true)
        #expect(messages.dropLast().last?.text == "Review the follow-up")
    }

    @Test func concurrentStreamedRepliesStayWithTheirRequestsInCompletionOrderAfterReload() async throws {
        let id = UUID()
        let peer = AgentConfig(name: "Peer agent", privacy: .thisMac, harness: .codex,
                               provider: .codexAccount, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([id], peers: [peer])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let agents = [AgentSession(config: agent), AgentSession(config: peer)]
        var launched: [AgentSession] = []

        try #require(chats.send("@test-agent Review A", to: id))
        let firstRequest = try #require(chats.rooms.first?.messages.last)
        chats.advance(agents: agents) { _, session, _ in
            launched.append(session)
            return .started
        }
        let first = try #require(launched.first)
        first.receiveStreamEvent(.textDelta(id: "reply", text: "First "))

        try #require(chats.send("@peer-agent Review B", to: id))
        let secondRequest = try #require(chats.rooms.first?.messages.last)
        chats.advance(agents: agents) { _, session, _ in
            launched.append(session)
            return .started
        }
        try #require(launched.count == 2)
        let second = launched[1]
        second.receiveStreamEvent(.textDelta(id: "reply", text: "Second "))
        first.receiveStreamEvent(.textDelta(id: "reply", text: "answer"))
        second.receiveStreamEvent(.textDelta(id: "reply", text: "answer"))
        try #require(chats.send("A newer request", to: id))
        #expect(chats.rooms.first?.messages.count == 3)

        // Feed each stream's finish event, then signal the harness exit through its callback.
        second.receiveStreamEvent(.finished(result: nil, isError: false, costUSD: nil))
        let finishSecond = try #require(second.onTurnEnded)
        finishSecond(second, true)
        first.receiveStreamEvent(.finished(result: nil, isError: false, costUSD: nil))
        let finishFirst = try #require(first.onTurnEnded)
        finishFirst(first, true)
        // A native input callback can run while completions are pending. Its save must survive
        // either completion, and the reply order still follows the harness callbacks.
        #expect(TaskChats(files: files).rooms.first?.messages.filter { $0.agentAuthorID != nil }.isEmpty == true)
        try #require(chats.send("Another request during completion", to: id))
        await chats.completionTask?.value

        let restored = TaskChats(files: files)
        let room = try #require(restored.rooms.first)
        // The newer request is still queued, so reloading can also add an interruption notice.
        let messages = room.messages.filter { $0.author == .user || $0.agentAuthorID != nil }
            .sorted { $0.orderInTranscript < $1.orderInTranscript }
        #expect(messages.map(\.text) ==
                [firstRequest.text, secondRequest.text, "A newer request", "Another request during completion",
                 "Second answer", "First answer"])
        let replies = messages.filter { $0.agentAuthorID != nil }
        #expect(replies.map(\.agentAuthorID) == [peer.id, agent.id])
        #expect(replies.map(\.originalUserMessageID) == [secondRequest.id, firstRequest.id])
    }

    @Test func trajectoryRetentionRemovesOldFilesWithoutRemovingMessages() async throws {
        let id = UUID()
        let files = try makeFixture([id])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let agentSession = AgentSession(config: agent)
        let count = TaskChatRunRecord.retainedRuns + 1
        for index in 0..<count {
            try #require(chats.send("Review request \(index)", to: id))
            var running: AgentSession?
            chats.advance(agents: [agentSession]) { _, session, _ in
                running = session
                return .started
            }
            let session = try #require(running)
            session.noticeFromApp("Run activity")
            session.onTurnEnded?(session, true)
            await chats.completionTask?.value
        }
        let messages = try #require(TaskChats(files: files).rooms.first?.messages)
        let notices = messages.filter { $0.author == .notice }
        #expect(notices.count == count)
        let folder = files.root.appendingPathComponent("task-chat-runs").appendingPathComponent(id.uuidString)
        let storedNames = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        #expect(Set(storedNames) == Set(notices.dropFirst().map { $0.id.uuidString + ".json" }))
    }

    @Test func trajectoryCapturesBoundedActivityWithoutRawToolContent() throws {
        let secret = "fixture-private-argument"
        let completed = ChatItem(id: "tests", kind: .step(name: "Shell", done: true, failed: false, output: secret),
                                 text: secret, toolInput: "swift test --filter \(secret)", toolDescription: secret)
        let failed = ChatItem(id: "edit", kind: .step(name: "apply_patch", done: true, failed: true, output: secret),
                              text: secret, toolInput: secret)
        let approval = ChatItem(id: "ask", kind: .approval(id: secret, linkOnly: true,
            url: URL(string: "https://example.com/\(secret)"), answer: nil), text: secret)
        let arbitrary = ChatItem(id: "tool", kind: .step(name: secret, done: false, failed: false, output: secret),
                                 text: secret)
        let now = Date()
        let record = TaskChatRunRecord(messageID: UUID(), memberID: agent.id, handle: "test-agent",
            originalUserMessageID: UUID(), requestMessageID: UUID(), startedAt: now, endedAt: now,
            outcome: .stopped, items: Array(repeating: completed, count: 250) + [failed, approval, arbitrary])
        #expect(record.steps.count == TaskChatRunRecord.retainedSteps)
        #expect(record.steps.suffix(3).map(\.status) == [.failed, .unfinished, .unfinished])
        #expect(record.digest == "stopped — Run Swift tests (finished), Edit a file (failed), Approval request (unfinished), Use a tool (unfinished)")
        let encoded = try JSONEncoder().encode(record)
        #expect(!String(decoding: encoded, as: UTF8.self).contains(secret))
    }

    @Test func aFailedRunCoolsDownTheSetupThatRanAndThePanelCanReadIt() async throws {
        let id = UUID()
        let peer = AgentConfig(name: "Peer agent", privacy: .thisMac, harness: .deepSeek,
                               provider: .ollama, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([id], peers: [peer])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try #require(chats.send("@test-agent Review the notes", to: id))
        var running: AgentSession?
        chats.advance(agents: [AgentSession(config: agent), AgentSession(config: peer)]) { _, session, _ in
            running = session
            return .started
        }
        let session = try #require(running)
        session.noticeFromApp("Codex stopped: workspace routing discovery timed out")
        session.onTurnEnded?(session, false)
        await chats.completionTask?.value

        // The record keeps what the stop was and where it happened, so health is not a guess.
        let folder = files.root.appendingPathComponent("task-chat-runs").appendingPathComponent(id.uuidString)
        let notice = try #require(chats.rooms.first?.messages.last { $0.author == .notice })
        let data = try Data(contentsOf: folder.appendingPathComponent(notice.id.uuidString).appendingPathExtension("json"))
        let record = try JSONDecoder().decode(TaskChatRunRecord.self, from: data)
        #expect(record.outcome == .failed)
        #expect(record.setup == TaskChats.setup(of: agent))
        #expect(record.failure?.contains("timed out") == true)
        #expect(record.healthSample.outcome == .failed)

        let status = try #require(chats.health(in: id, memberID: agent.id, setup: TaskChats.setup(of: agent)))
        #expect(status.failed == 1)
        #expect(status.lastFailure == .timedOut)
        #expect(status.isCoolingDown)
        #expect(status.summary == "0 of 1 finished")
        // The same member on another computer, and a member that never ran, are not held back.
        #expect(chats.health(in: id, memberID: agent.id, setup: "other|setup")?.isCoolingDown == false)
        #expect(chats.health(in: id, memberID: peer.id, setup: TaskChats.setup(of: peer))?.state == .untested)
        #expect(chats.health(in: UUID(), memberID: agent.id, setup: nil) == nil)
    }

    @Test func messagesSavedWithoutAnOrderAreNumberedInStoredOrderOnLoad() throws {
        let id = UUID()
        let files = try makeFixture([id])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let storage = files.root.appendingPathComponent("task-chats.json")
        var rooms = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [[String: Any]])
        let messages = ["first", "second", "third"].map { TaskChatMessage(author: .notice, text: $0) }
        rooms[0]["messages"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(messages))
        try JSONSerialization.data(withJSONObject: rooms).write(to: storage)

        let chats = TaskChats(files: files)
        #expect(chats.rooms.first?.messages.map(\.text) == ["first", "second", "third"])
        #expect(chats.rooms.first?.messages.map(\.orderInTranscript) == [1, 2, 3])

        // The numbering is derived from the stored order, so a reload keeps it.
        #expect(TaskChats(files: files).rooms.first?.messages.map(\.orderInTranscript) == [1, 2, 3])
    }

    @Test func aSavedChatRemembersWhereItsFilesWereStaged() {
        let path = "/home/sai/work/agent-s-attachments/B/0/report.pdf"
        let session = AgentSession(config: agent)
        session.restoreConversationAttachments([path], isLocal: false)
        #expect(session.conversationAttachmentPaths == [path])
        #expect(!session.conversationAttachmentsAreLocal)

        let saved = session.saved
        #expect(saved.stagedAttachmentPaths == [path])
        #expect(AgentSession(saved: saved).conversationAttachmentPaths == [path])

        let mac = AgentSession(config: agent)
        mac.restoreConversationAttachments(["/Users/ang/notes.txt"], isLocal: true)
        #expect(AgentSession(saved: mac.saved).conversationAttachmentsAreLocal)
    }

    @Test func aSavedRoomRecoversTaskTitlesThatCopiedTheClassifierExample() throws {
        let roomID = UUID()
        try withRooms([roomID]) { chats, files in
            try #require(chats.send("prepare a kick off for december", to: roomID))
            let request = try #require(chats.rooms.first?.messages.first)
            let storage = files.root.appendingPathComponent("task-chats.json")
            var rooms = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [[String: Any]])
            var index = GroupChatTaskIndex()
            index.tasks = [GroupChatTask(id: request.id, title: GroupChatTaskRecognition.copiedExampleTitle),
                           GroupChatTask(id: UUID(), title: "Draft release notes")]
            rooms[0]["taskIndex"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(index))
            try JSONSerialization.data(withJSONObject: rooms).write(to: storage)

            let reopened = TaskChats(files: files)
            #expect(reopened.rooms.first?.taskIndex?.tasks.map(\.title)
                == ["prepare a kick off for december", "Draft release notes"])

            // The recovered title is what the next save writes, so the room never reads the example again.
            try #require(reopened.updateTask(request.id, in: roomID, status: .done))
            let stored = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [[String: Any]])
            let titles = (stored[0]["taskIndex"] as? [String: Any])?["tasks"] as? [[String: Any]]
            #expect(titles?.first?["title"] as? String == "prepare a kick off for december")
        }
    }

    @Test func aSavedChatRecoversTaskTitlesThatCopiedTheClassifierExample() {
        let request = ChatItem(id: UUID().uuidString, kind: .user,
                               text: "@codex-local create PRs for the latest updates")
        let taskID = IndividualTaskTranscript.messageID(for: request.id)
        var index = GroupChatTaskIndex()
        index.tasks = [GroupChatTask(id: taskID, title: GroupChatTaskRecognition.copiedExampleTitle)]
        index.assign(to: taskID, requestID: taskID)
        let saved = SavedAgent(config: agent, items: [request], sessions: [:], individualTaskIndex: index)
        let restored = AgentSession(saved: saved)
        #expect(restored.retitledLegacyTasks == 1)
        #expect(restored.individualTaskIndex.tasks.map(\.title) == ["create PRs for the latest updates"])
        #expect(restored.saved.individualTaskIndex?.tasks.first?.title == "create PRs for the latest updates")
    }

    @Test func aSessionWithoutStagedFilesSavesNothingExtra() {
        #expect(AgentSession(config: agent).saved.stagedAttachmentPaths == nil)
    }

    @Test func aThisMacFollowUpReadsTheRoomsFilesAfterTurnCleanupAndReload() throws {
        let roomID = UUID()
        let files = try makeFixture([roomID])
        defer { try? FileManager.default.removeItem(at: files.root) }
        var chats: TaskChats? = TaskChats(files: files)
        let note = files.root.appendingPathComponent("notes.txt")
        try Data("Notes".utf8).write(to: note)
        try #require(chats?.send("@test-agent Review the notes", to: roomID, attachmentURLs: [note]))

        var handed: ChatAttachments?
        var session: AgentSession?
        chats?.advance(agents: [AgentSession(config: agent)]) { _, started, attachments in
            session = started
            handed = attachments
            return .started
        }
        let batch = try #require(handed)
        // This Mac is handed the room's own files, and the cleanup at the end of the turn must not
        // delete them — that cleanup is what used to leave the recorded paths pointing at nothing.
        let reused = try batch.reusingInPlace()
        let path = try #require(reused.files.first?.path)
        #expect(try String(contentsOfFile: path, encoding: .utf8) == "Notes")
        reused.discard()
        #expect(FileManager.default.fileExists(atPath: path))

        // The turn reports what it staged. Paths on this Mac are the room's own copy, so nothing is
        // recorded for them — otherwise the next turn would think it already had a copy and name
        // nothing at all.
        let source = try #require(chats?.sourceAttachments(in: roomID))
        session?.onStagedAttachments?(reused.files.map(\.path), true, [])
        #expect(chats?.stagedAttachments(sourceBatchID: source.batchID, destination: "thisMac",
                                         in: roomID) == nil)

        // The room survives a relaunch, and a follow-up still resolves to a file that can be read.
        chats = nil
        let reloaded = TaskChats(files: files)
        try #require(reloaded.send("@test-agent Now run it", to: roomID))
        var followUp: ChatAttachments?
        reloaded.advance(agents: [AgentSession(config: agent)]) { _, _, attachments in
            followUp = attachments
            return .started
        }
        let again = try #require(followUp)
        let reread = try again.reusingInPlace()
        #expect(try String(contentsOfFile: try #require(reread.files.first?.path), encoding: .utf8) == "Notes")
    }

    @Test func aFollowUpAboutAnEarlierAttachmentGetsThatAttachment() throws {
        let roomID = UUID()
        let files = try makeFixture([roomID])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let notes = files.root.appendingPathComponent("notes.txt")
        let report = files.root.appendingPathComponent("report.pdf")
        try Data("Notes".utf8).write(to: notes)
        try Data("Report".utf8).write(to: report)
        try #require(chats.send("@test-agent Review the notes", to: roomID, attachmentURLs: [notes]))
        let notesMessage = try #require(chats.rooms.first?.messages.last?.id)
        try #require(chats.send("@test-agent Review the report", to: roomID, attachmentURLs: [report]))

        // A reply to the message that carried the notes gets the notes, not the newer report.
        try #require(chats.send("@test-agent Run the notes file", to: roomID, replyTo: notesMessage))
        var handed: ChatAttachments?
        chats.advance(agents: [AgentSession(config: agent)]) { _, _, attachments in
            handed = attachments
            return .started
        }
        let batch = try #require(handed)
        #expect(batch.files.map(\.lastPathComponent) == ["notes.txt"])

        // A message about something else is not given the room's files at all.
        try #require(chats.send("@test-agent What is the weather", to: roomID))
        var unrelated: ChatAttachments?
        chats.advance(agents: [AgentSession(config: agent)]) { _, _, attachments in
            unrelated = attachments
            return .started
        }
        #expect(unrelated == nil)
    }

    @Test func aReplacedOversizedFileIsRefusedOnAFollowUp() throws {
        let roomID = UUID()
        let files = try makeFixture([roomID])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let big = files.root.appendingPathComponent("big.bin")
        FileManager.default.createFile(atPath: big.path, contents: nil)
        let handle = try FileHandle(forWritingTo: big)
        try handle.truncate(atOffset: UInt64(ChatAttachments.maximumFileBytes) + 1)
        try handle.close()
        try #require(chats.send("@test-agent Review the big file", to: roomID, attachmentURLs: [big]))

        // The identity is recorded when the file is attached, so the check can be a real comparison.
        let source = try #require(chats.sourceAttachments(in: roomID))
        #expect(source.hasLocalReferences)
        #expect(source.localReferenceIdentities?["0"] != nil)

        // A different file now sits at the same path.
        try FileManager.default.removeItem(at: big)
        try Data("different".utf8).write(to: big)

        var handed: ChatAttachments?
        chats.advance(agents: [AgentSession(config: agent)]) { _, _, attachments in
            handed = attachments
            return .started
        }
        let batch = try #require(handed)
        #expect(throws: (any Error).self) { try batch.reusingInPlace() }
    }

    @Test(arguments: [Harness.deepSeek, .claudeCode], [false, true])
    func busySandboxMemberStartsAnExplicitCloneInParallel(harness: Harness, automatic: Bool) throws {
        let roomID = UUID()
        let otherRoomID = UUID()
        let config = AgentConfig(name: "Test agent", privacy: .localVM, harness: harness,
                                 provider: .openRouter, ollamaModel: "", openRouterModel: "test-model")
        let files = try makeFixture([roomID, otherRoomID], primary: config)
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let agents = [AgentSession(config: config)]
        let shell = GuestShell(files: files, mac: "", forwardedSSHPort: nil)

        try #require(chats.send("@test-agent Review the notes", to: roomID))
        chats.advance(agents: agents) { prompt, session, _ in
            // This test runs on the main actor without suspending. Stop before async guest I/O.
            session.send(prompt, harness: harness, shell: shell, ip: "127.0.0.1", model: "test-model",
                         ollamaURL: "http://127.0.0.1:20000", provider: .openRouter, apiKey: nil, tunnel: nil) { nil }
            return .started
        }
        let original = try #require(chats.activeRuns(for: roomID).first?.session)
        defer { original.stop() }
        try #require(chats.send("@test-agent Review the build", to: roomID))
        chats.setAutoApproveActions(automatic, for: roomID)
        if automatic {
            let message = try #require(chats.rooms.first { $0.id == roomID }?.messages.last)
            _ = try #require(chats.createTask(from: message, title: "Review build", in: roomID))
            #expect(chats.busyOffers(in: roomID, agents: agents).isEmpty)
        } else {
            let offer = try #require(chats.busyOffers(in: roomID, agents: agents).first)
            #expect(offer.canSteer == (harness == .deepSeek))
            try #require(offer.canClone)
            chats.advance(agents: agents) { _, _, _ in
                Issue.record("The second reply started before the user chose to clone.")
                return .started
            }

            chats.resolveBusyOffer(offer.id, for: original.id, choice: .clone, agents: agents)
        }
        chats.advance(agents: agents) { _, session, _ in
            #expect(chats.blockingRun(for: session) == nil)
            return .started
        }
        let clone = try #require(chats.activeRuns(for: roomID).first { $0.cloneNumber == 1 }?.session)
        #expect(original.isRunning)
        #expect(clone.modelCredentialID == original.modelCredentialID)
        #expect(original.sandboxRunID == config.id)
        #expect(clone.sandboxRunID == clone.id)
        #expect(clone.sandboxRunID != original.sandboxRunID)

        if automatic && harness == .deepSeek {
            // The fixture has not started guest I/O, so steering must fall back to a queued
            // follow-up without prompting or launching another clone.
            let parent = try #require(chats.activeRuns(for: roomID).first { $0.session === original })
            try #require(chats.send("@test-agent Include the appendix", to: roomID,
                                    replyTo: parent.originalUserMessageID))
            chats.advance(agents: agents) { _, _, _ in
                Issue.record("A correction to the original request launched another run.")
                return .started
            }
            #expect(chats.busyOffers(in: roomID, agents: agents).isEmpty)
            #expect(chats.rooms.first { $0.id == roomID }?.messages.last?.text.contains("Queued as a new request") == true)
        }

        try #require(chats.send("@test-agent Review the logs", to: otherRoomID))
        chats.advance(agents: agents) { _, session, _ in
            #expect(chats.blockingRun(for: session)?.session === original)
            return .wait("Busy")
        }
        #expect(chats.activeRuns(for: otherRoomID).isEmpty)
    }

    @Test func twoMembersOnTheSameComputerStageTheFilesOnce() throws {
        let roomID = UUID()
        let first = AgentConfig(name: "First agent", privacy: .localVM, harness: .deepSeek,
                                provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let second = AgentConfig(name: "Second agent", privacy: .localVM, harness: .deepSeek,
                                 provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([roomID], peers: [second], primary: first)
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let note = files.root.appendingPathComponent("notes.txt")
        try Data("Notes".utf8).write(to: note)
        try #require(chats.send("@first-agent @second-agent Review the notes", to: roomID, attachmentURLs: [note]))

        // Both replies are in flight at once: the first stages the files, and the second must reuse
        // that copy instead of copying the same batch onto the same computer again.
        var stagingOperations = 0
        var secondPaths: [String] = []
        chats.advance(agents: [AgentSession(config: first), AgentSession(config: second)]) { _, session, attachments in
            if attachments != nil {
                stagingOperations += 1
                let batch = UUID()
                session.onStagedAttachments?(
                    ["/home/sai/work/agent-s-attachments/\(batch.uuidString)/0/notes.txt"], false, [batch])
            } else if session.modelCredentialID == second.id {
                secondPaths = session.conversationAttachmentPaths
            }
            return .started
        }
        #expect(stagingOperations == 1)
        #expect(secondPaths.count == 1)
    }

    @Test func aSaiFollowUpGetsTheRoomsFiles() async throws {
        let roomID = UUID()
        let sai = AgentConfig(name: "Sai agent", privacy: .remote, harness: .sai,
                              provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([roomID], primary: sai)
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let note = files.root.appendingPathComponent("notes.txt")
        try Data("Notes".utf8).write(to: note)
        try #require(chats.send("@sai-agent Review the notes", to: roomID, attachmentURLs: [note]))

        // The cloud computer keeps nothing between runs, so the follow-up uploads the room's copy too.
        var uploads = 0
        var first: AgentSession?
        chats.advance(agents: [AgentSession(config: sai)]) { _, session, attachments in
            if attachments != nil { uploads += 1 }
            first = session
            return .started
        }
        let running = try #require(first)
        running.onTurnEnded?(running, true)
        await chats.completionTask?.value

        try #require(chats.send("@sai-agent Now run it", to: roomID))
        chats.advance(agents: [AgentSession(config: sai)]) { _, _, attachments in
            if attachments != nil { uploads += 1 }
            return .started
        }
        #expect(uploads == 2)
    }

    @Test func theKeepListUsesTheStagedFolderNotTheUploadId() async throws {
        let roomID = UUID()
        let guest = AgentConfig(name: "Guest agent", privacy: .localVM, harness: .deepSeek,
                                provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([roomID], primary: guest)
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let note = files.root.appendingPathComponent("notes.txt")
        try Data("Notes".utf8).write(to: note)
        try #require(chats.send("@guest-agent Review the notes", to: roomID, attachmentURLs: [note]))
        let uploadID = try #require(chats.rooms.first?.messages.last?.attachmentBatchID)

        var running: AgentSession?
        chats.advance(agents: [AgentSession(config: guest)]) { _, session, _ in
            running = session
            return .started
        }
        let batch = UUID()
        let session = try #require(running)
        session.onStagedAttachments?(["/home/sai/work/agent-s-attachments/\(batch.uuidString)/0/notes.txt"],
                                     false, [batch])
        session.restoreConversationAttachments(
            ["/home/sai/work/agent-s-attachments/\(batch.uuidString)/0/notes.txt"], isLocal: false, batchIDs: [batch])
        session.onTurnEnded?(session, true)
        await chats.completionTask?.value

        // The folder staging created is what the sweep must keep; the Mac upload id names another one.
        #expect(chats.attachmentBatchesInUse.contains(batch))
        #expect(!chats.attachmentBatchesInUse.contains(uploadID))
    }

    @Test func aStagedCopyIsReusedOnlyOnTheComputerThatMadeIt() {
        let source = UUID()
        let other = UUID()
        let copy = TaskChatStagedAttachments(sourceBatchID: source, destination: "localVM",
                                             paths: ["/home/sai/work/agent-s-attachments/A/0/notes.txt"],
                                             batchIDs: [UUID()])
        let staged = [TaskChats.stagingKey(sourceBatchID: source, destination: "localVM"): copy]
        #expect(TaskChats.stagedForRestore(staged, sourceBatchID: source, destination: "localVM")?.paths.count == 1)
        #expect(TaskChats.stagedForRestore(staged, sourceBatchID: source, destination: "remote:box:") == nil)
        #expect(TaskChats.stagedForRestore(staged, sourceBatchID: source, destination: "thisMac") == nil)
        // A different attachment message is a different source, so its follow-up stages separately.
        #expect(TaskChats.stagedForRestore(staged, sourceBatchID: other, destination: "localVM") == nil)
        #expect(TaskChats.stagedForRestore(nil, sourceBatchID: source, destination: "localVM") == nil)
    }

    @Test func aQuotedReplyAboutAnOlderUploadGetsThatUploadNotTheNewestOne() throws {
        let roomID = UUID()
        let files = try makeFixture([roomID])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let notes = files.root.appendingPathComponent("notes.txt")
        let report = files.root.appendingPathComponent("report.pdf")
        try Data("Notes".utf8).write(to: notes)
        try Data("Report".utf8).write(to: report)

        try #require(chats.send("@test-agent Review the notes", to: roomID, attachmentURLs: [notes]))
        let notesMessage = try #require(chats.rooms.first?.messages.last?.id)
        // A reply about the notes that carries no files of its own.
        try #require(chats.send("@test-agent Run the notes file", to: roomID, replyTo: notesMessage))
        let aboutNotes = try #require(chats.rooms.first?.messages.last?.id)
        // A newer upload arrives before that reply is quoted.
        try #require(chats.send("@test-agent Review the report", to: roomID, attachmentURLs: [report]))
        let reportMessage = try #require(chats.rooms.first?.messages.last?.id)
        // Quoting the reply resolves through it to the notes. Considering the newer upload before the
        // quoted message's own lineage is what used to hand this reply the report instead.
        try #require(chats.send("@test-agent What did that produce", to: roomID, replyTo: aboutNotes))
        let quoted = try #require(chats.rooms.first?.messages.last?.id)

        #expect(chats.resolvedSourceMessageID(forMessage: quoted, in: roomID) == notesMessage)
        #expect(chats.resolvedSourceMessageID(forMessage: reportMessage, in: roomID) == reportMessage)
    }

    @Test func aMessageThatNamesSomeoneElseDoesNotInheritTheUploadItFollows() throws {
        let roomID = UUID()
        let first = AgentConfig(name: "First agent", privacy: .localVM, harness: .deepSeek,
                                provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let second = AgentConfig(name: "Second agent", privacy: .localVM, harness: .deepSeek,
                                 provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([roomID], peers: [second], primary: first)
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let notes = files.root.appendingPathComponent("notes.txt")
        let report = files.root.appendingPathComponent("report.pdf")
        try Data("Notes".utf8).write(to: notes)
        try Data("Report".utf8).write(to: report)

        try #require(chats.send("@first-agent Review the notes", to: roomID, attachmentURLs: [notes]))
        let upload = try #require(chats.rooms.first?.messages.last?.id)
        // The same audience continues the work, so it keeps the files.
        try #require(chats.send("@first-agent Now run it", to: roomID))
        let continuation = try #require(chats.rooms.first?.messages.last?.id)
        #expect(chats.resolvedSourceMessageID(forMessage: continuation, in: roomID) == upload)

        // Naming somebody else makes it a new request. Sitting directly after an upload is not
        // enough to inherit it — that is what used to hand the files to an unrelated ask.
        try #require(chats.send("@first-agent Review the report", to: roomID, attachmentURLs: [report]))
        try #require(chats.send("@second-agent What is the weather", to: roomID))
        let unrelated = try #require(chats.rooms.first?.messages.last?.id)
        #expect(chats.resolvedSourceMessageID(forMessage: unrelated, in: roomID) == nil)
    }

    @Test func anUploadStaysResolvableAfterManyNewerOnes() throws {
        let roomID = UUID()
        let files = try makeFixture([roomID])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        var firstUpload: UUID?
        for index in 0 ..< 13 {
            let file = files.root.appendingPathComponent("file-\(index).txt")
            try Data("File \(index)".utf8).write(to: file)
            try #require(chats.send("@test-agent Review file \(index)", to: roomID, attachmentURLs: [file]))
            if index == 0 { firstUpload = chats.rooms.first?.messages.last?.id }
        }
        // A queued reply can still be about the first upload, and the user can still quote its
        // message, so a newer upload is no reason to forget it.
        let first = try #require(firstUpload)
        #expect(chats.sourceAttachments(forMessage: first, in: roomID) != nil)
        #expect(chats.resolvedSourceMessageID(forMessage: first, in: roomID) == first)
    }

    @Test func filesSavedByAnEarlierBuildAreRecoveredForAFollowUp() throws {
        let roomID = UUID()
        let files = try makeFixture([roomID])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let note = files.root.appendingPathComponent("notes.txt")
        try Data("Notes".utf8).write(to: note)
        let original = TaskChats(files: files)
        try #require(original.send("@test-agent Review the notes", to: roomID, attachmentURLs: [note]))
        // Rewrite the store the way an earlier build left it: the message keeps the batch id and the
        // names, the folder is on disk, and there is no source dictionary to resolve through.
        try stripSourceAttachments(from: files)

        let reloaded = TaskChats(files: files)
        try #require(reloaded.send("@test-agent Now run it", to: roomID))
        var handed: ChatAttachments?
        reloaded.advance(agents: [AgentSession(config: agent)]) { _, _, attachments in
            handed = attachments
            return .started
        }
        let batch = try #require(handed)
        let reused = try batch.reusingInPlace()
        #expect(try String(contentsOfFile: try #require(reused.files.first?.path), encoding: .utf8) == "Notes")
    }

    @Test func aRememberedCopyKeepsTheRoomsFilesAvailableForRestaging() async throws {
        let roomID = UUID()
        let guest = AgentConfig(name: "Guest agent", privacy: .localVM, harness: .deepSeek,
                                provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([roomID], primary: guest)
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let note = files.root.appendingPathComponent("notes.txt")
        try Data("Notes".utf8).write(to: note)
        try #require(chats.send("@guest-agent Review the notes", to: roomID, attachmentURLs: [note]))

        var running: AgentSession?
        chats.advance(agents: [AgentSession(config: guest)]) { _, session, _ in
            running = session
            return .started
        }
        let batch = UUID()
        let path = "/home/sai/work/agent-s-attachments/\(batch.uuidString)/0/notes.txt"
        let first = try #require(running)
        first.onStagedAttachments?([path], false, [batch])
        first.onTurnEnded?(first, true)
        await chats.completionTask?.value

        try #require(chats.send("@guest-agent Now run it", to: roomID))
        var followUp: AgentSession?
        var handed: ChatAttachments?
        chats.advance(agents: [AgentSession(config: guest)]) { _, session, attachments in
            followUp = session
            handed = attachments
            return .started
        }
        // The remembered copy is used, so nothing is staged again...
        #expect(handed == nil)
        #expect(followUp?.conversationAttachmentPaths == [path])
        // ...and the room's own files stay reachable, so a copy the guest lost can be staged again.
        #expect(followUp?.rememberedAttachmentSource != nil)
    }

    @Test func aSecondReplyWaitsForTheTransferThatIsAlreadyInFlight() throws {
        let roomID = UUID()
        let first = AgentConfig(name: "First agent", privacy: .localVM, harness: .deepSeek,
                                provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let second = AgentConfig(name: "Second agent", privacy: .localVM, harness: .deepSeek,
                                 provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([roomID], peers: [second], primary: first)
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let note = files.root.appendingPathComponent("notes.txt")
        try Data("Notes".utf8).write(to: note)
        try #require(chats.send("@first-agent @second-agent Review the notes", to: roomID, attachmentURLs: [note]))

        var sessions: [UUID: AgentSession] = [:]
        var transfers = 0
        let launch: (String, AgentSession, ChatAttachments?) -> TaskChatLaunchResult = { _, session, attachments in
            sessions[session.modelCredentialID] = session
            if attachments != nil { transfers += 1 }
            return .started
        }
        chats.advance(agents: [AgentSession(config: first), AgentSession(config: second)], launch: launch)
        // The first reply is still transferring, so the second waits instead of writing a duplicate.
        #expect(transfers == 1)
        #expect(sessions.count == 1)

        let running = try #require(sessions.values.first)
        let batch = UUID()
        let path = "/home/sai/work/agent-s-attachments/\(batch.uuidString)/0/notes.txt"
        running.onStagedAttachments?([path], false, [batch])

        chats.advance(agents: [AgentSession(config: first), AgentSession(config: second)], launch: launch)
        #expect(transfers == 1)
        #expect(sessions.count == 2)
        let waiting = try #require(sessions.values.first { $0 !== running })
        #expect(waiting.conversationAttachmentPaths == [path])
    }

    @Test func aFollowUpStillWorksAfterTheTurnEndsThroughItsOwnCallback() async throws {
        let roomID = UUID()
        let files = try makeFixture([roomID])
        defer { try? FileManager.default.removeItem(at: files.root) }
        var chats: TaskChats? = TaskChats(files: files)
        let note = files.root.appendingPathComponent("notes.txt")
        try Data("Notes".utf8).write(to: note)
        try #require(chats?.send("@test-agent Review the notes", to: roomID, attachmentURLs: [note]))

        var session: AgentSession?
        var handed: ChatAttachments?
        chats?.advance(agents: [AgentSession(config: agent)]) { _, started, attachments in
            session = started
            handed = attachments
            return .started
        }
        let reused = try #require(handed).reusingInPlace()
        let path = try #require(reused.files.first?.path)
        // End the turn the way the app does, so the cleanup the harness runs is part of the test
        // rather than a launch closure that never finishes.
        let running = try #require(session)
        running.onTurnEnded?(running, true)
        await chats?.completionTask?.value
        #expect(FileManager.default.fileExists(atPath: path))

        chats = nil
        let reloaded = TaskChats(files: files)
        try #require(reloaded.send("@test-agent Now run it", to: roomID))
        var followUp: ChatAttachments?
        reloaded.advance(agents: [AgentSession(config: agent)]) { _, _, attachments in
            followUp = attachments
            return .started
        }
        let again = try #require(followUp).reusingInPlace()
        #expect(try String(contentsOfFile: try #require(again.files.first?.path), encoding: .utf8) == "Notes")
    }

    /// Leave the store as an earlier build wrote it: the message names its batch, and no room keeps a
    /// source dictionary.
    private func stripSourceAttachments(from files: GuestFiles) throws {
        let url = files.root.appendingPathComponent("task-chats.json")
        guard var rooms = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [[String: Any]] else {
            return
        }
        for index in rooms.indices {
            rooms[index].removeValue(forKey: "sourceAttachments")
            guard var messages = rooms[index]["messages"] as? [[String: Any]] else { continue }
            for message in messages.indices { messages[message].removeValue(forKey: "attachmentSourceMessageID") }
            rooms[index]["messages"] = messages
        }
        try JSONSerialization.data(withJSONObject: rooms).write(to: url)
    }

    private func withRooms(_ roomIDs: [UUID], test: (TaskChats, GuestFiles) throws -> Void) throws {
        let files = try makeFixture(roomIDs)
        defer { try? FileManager.default.removeItem(at: files.root) }
        try test(TaskChats(files: files), files)
    }

    enum ReviewRecipient: CaseIterable {
        case automatic, mentionAuthor, selectAuthor
    }

    @Test(arguments: ReviewRecipient.allCases)
    func aReviewHonorsExplicitRecipientsAndOtherwiseChoosesAnotherMember(recipient: ReviewRecipient) throws {
        let roomID = UUID()
        let peer = AgentConfig(name: "Review peer", privacy: .localVM, harness: .codex,
                               provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let original = TaskChatMessage(author: .user, text: "Open a PR for the notes.")
        let author = TaskChatMessage(
            author: .bot(id: agent.id, name: "\(agent.name) · Clone 2", avatarColor: nil, avatarImage: nil),
            text: "Opened https://github.com/example/project/pull/12", originalUserMessageID: original.id)
        let files = try makeFixture([roomID], peers: [peer], messages: [original, author])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let handle = try #require(chats.rooms.first?.members.first { $0.id == agent.id }?.handle)
        let text = (recipient == .mentionAuthor ? "@\(handle) " : "") + "Review this PR"
        try #require(chats.send(text, to: roomID, replyTo: author.id,
                                replyRecipient: recipient == .selectAuthor ? agent.id : nil))
        #expect(chats.rooms.first?.messages.last?.replyToMessageID == author.id)

        var members: [UUID] = []
        chats.advance(agents: [AgentSession(config: agent), AgentSession(config: peer)]) { prompt, session, _ in
            members.append(session.modelCredentialID)
            #expect(prompt.contains(author.text))
            return .started
        }
        #expect(members == [recipient == .automatic ? peer.id : agent.id])
    }

    @Test func aQuotedReplyCanBeHandedToAnotherMember() throws {
        let roomID = UUID()
        let peer = AgentConfig(name: "Review peer", privacy: .localVM, harness: .codex,
                               provider: .openRouter, ollamaModel: "", openRouterModel: "")
        let original = TaskChatMessage(author: .user, text: "Open a PR for the notes.")
        let author = TaskChatMessage(
            author: .bot(id: agent.id, name: "\(agent.name) · Clone 2", avatarColor: nil, avatarImage: nil),
            text: "Opened https://github.com/example/project/pull/12", originalUserMessageID: original.id)
        let files = try makeFixture([roomID], peers: [peer], messages: [original, author])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)

        // The quote stays, but the person picked another member to answer it.
        try #require(chats.send("Please take this over", to: roomID, replyTo: author.id, replyRecipient: peer.id))

        var started: [UUID] = []
        chats.advance(agents: [AgentSession(config: agent), AgentSession(config: peer)]) { _, session, _ in
            started.append(session.modelCredentialID)
            return .started
        }
        #expect(started == [peer.id])
        // The message still points at the quote, so the transcript shows what was answered.
        #expect(chats.rooms.first?.messages.last?.replyToMessageID == author.id)
    }

    private func makeFixture(_ roomIDs: [UUID], peers: [AgentConfig] = [],
                             primary: AgentConfig? = nil, messages: [TaskChatMessage] = []) throws -> GuestFiles {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        let files = GuestFiles(root: root)
        try files.ensureFolders()
        let agents = [primary ?? agent] + peers
        let members = TaskChatRouting.members(for: agents.map { ($0.id, $0.name) })
        let routes = Dictionary(uniqueKeysWithValues: agents.map { agent in
            var route = agent
            route.name = ""
            route.autoApproveActions = false
            return (agent.id, route)
        })
        let stream = JSONEncoder()
        let seed = try roomIDs.map { id in
            [
                "id": id.uuidString,
                "title": "Test room",
                "members": try JSONSerialization.jsonObject(with: stream.encode(members)),
                "messages": try JSONSerialization.jsonObject(with: stream.encode(messages)),
                "routes": try JSONSerialization.jsonObject(with: stream.encode(routes)),
                "unfinishedRuns": 0,
                "reservedHandles": [],
            ] as [String: Any]
        }
        try JSONSerialization.data(withJSONObject: seed).write(to: root.appendingPathComponent("task-chats.json"))
        return files
    }
}

extension TaskChatsTests {
    @Test func groupMemoryPersistsAndOnlyReachesTheSelectedRoom() throws {
        let first = UUID(), second = UUID()
        let files = try makeFixture([first, second])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        try chats.saveGroupMemory("Short replies", in: first, restoring: false)
        let reloaded = TaskChats(files: files)
        #expect(reloaded.rooms.first { $0.id == second }?.sharedMemory == nil)
        try #require(reloaded.send("@test-agent hello", to: first))
        var input: AgentMemory?
        reloaded.advance(agents: [AgentSession(config: agent)]) { _, session, _ in
            input = session.groupMemoryInput
            return .started
        }
        #expect(input?.document(.private) == "Short replies")
        try reloaded.saveGroupMemory("Detailed replies", in: first, restoring: false)
        #expect(input?.revision != reloaded.rooms.first { $0.id == first }?.sharedMemory?.revision)
    }
}

import Foundation
import Testing
import AgentSCore
@testable import AgentS

@MainActor
struct TaskChatsTests {
    private let agent = AgentConfig(name: "Test agent", privacy: .thisMac, harness: .codex,
                                    provider: .codexAccount, ollamaModel: "", openRouterModel: "")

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
        #expect(!session.isRunning)
        #expect(!chats.hasActiveRuns)
        #expect(TaskChats(files: files).rooms.isEmpty)
    }

    @Test func completedActivityIsSharedWithAnotherMemberAfterReloadAndDeletedWithTheRoom() throws {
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

    @Test func aMemberThatStopsHandsTheRequestToAnotherMember() throws {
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

    @Test func aMemberTheUserAddressedKeepsItsOwnStop() throws {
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

        #expect(chats.replyQueue(in: id, excluding: []).count == 0)
        #expect(chats.rooms.first?.messages.contains { $0.text.contains("is taking over") } == false)
    }

    @Test func aFailureTheUserHasToClearDoesNotMoveTheRequest() throws {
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

        #expect(chats.replyQueue(in: id, excluding: []).count == 0)
        #expect(chats.rooms.first?.messages.contains { $0.text.contains("is taking over") } == false)
    }

    @Test func trajectoryRetentionRemovesOldFilesWithoutRemovingMessages() throws {
        let id = UUID()
        try withRooms([id]) { chats, files in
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
            }
            let messages = try #require(TaskChats(files: files).rooms.first?.messages)
            let notices = messages.filter { $0.author == .notice }
            #expect(notices.count == count)
            let folder = files.root.appendingPathComponent("task-chat-runs").appendingPathComponent(id.uuidString)
            let storedNames = try FileManager.default.contentsOfDirectory(atPath: folder.path)
            #expect(Set(storedNames) == Set(notices.dropFirst().map { $0.id.uuidString + ".json" }))
        }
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

    @Test func aFailedRunCoolsDownTheSetupThatRanAndThePanelCanReadIt() throws {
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

    @Test func aSessionWithoutStagedFilesSavesNothingExtra() {
        #expect(AgentSession(config: agent).saved.stagedAttachmentPaths == nil)
    }

    @Test func aFollowUpHandsAnotherMemberTheRoomsFiles() throws {
        let roomID = UUID()
        let peer = AgentConfig(name: "Peer agent", privacy: .thisMac, harness: .codex,
                               provider: .codexAccount, ollamaModel: "", openRouterModel: "")
        let files = try makeFixture([roomID], peers: [peer])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let note = files.root.appendingPathComponent("notes.txt")
        try Data("Notes".utf8).write(to: note)
        try #require(chats.send("@test-agent Review the notes", to: roomID, attachmentURLs: [note]))
        #expect(chats.sourceAttachments(in: roomID)?.names == ["notes.txt"])

        // The first member replies and records where its own copy went.
        var first: AgentSession?
        chats.advance(agents: [AgentSession(config: agent), AgentSession(config: peer)]) { _, session, _ in
            first = session
            return .started
        }
        let session = try #require(first)
        let staged = "/Users/ang/work/agent-s-attachments/A/0/notes.txt"
        session.restoreConversationAttachments([staged], isLocal: true)
        session.onTurnEnded?(session, true)
        #expect(chats.stagedAttachments(for: agent.id, in: roomID)?.paths == [staged])

        // A text-only follow-up addressed to the other member still gets the room's copies, even
        // though that member never staged them itself.
        try #require(chats.send("@peer-agent Now run it", to: roomID))
        var handed: ChatAttachments?
        chats.advance(agents: [AgentSession(config: agent), AgentSession(config: peer)]) { _, session, attachments in
            if session.modelCredentialID == peer.id { handed = attachments }
            return .wait("Fixture")
        }
        #expect(handed != nil)
    }

    @Test func twoRepliesForTheSameMemberKeepBothSetsOfFiles() throws {
        let roomID = UUID()
        let files = try makeFixture([roomID])
        defer { try? FileManager.default.removeItem(at: files.root) }
        let chats = TaskChats(files: files)
        let first = "/Users/ang/work/agent-s-attachments/A/0/notes.txt"
        let second = "/Users/ang/work/agent-s-attachments/B/0/report.pdf"

        func complete(recording path: String, message: String) throws {
            try #require(chats.send("@test-agent \(message)", to: roomID))
            var running: AgentSession?
            chats.advance(agents: [AgentSession(config: agent)]) { _, session, _ in
                running = session
                return .started
            }
            let session = try #require(running)
            session.restoreConversationAttachments([path], isLocal: true)
            session.onTurnEnded?(session, true)
        }

        try complete(recording: first, message: "Review the notes")
        try complete(recording: second, message: "Review the report")
        // Two replies for one member merge into the latest room state instead of replacing it.
        #expect(chats.stagedAttachments(for: agent.id, in: roomID)?.paths == [first, second])
    }

    @Test func theKeepListUsesTheStagedFolderNotTheUploadId() throws {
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
        session.restoreConversationAttachments(
            ["/home/sai/work/agent-s-attachments/\(batch.uuidString)/0/notes.txt"], isLocal: false, batchIDs: [batch])
        session.onTurnEnded?(session, true)

        // The folder staging created is what the sweep must keep; the Mac upload id names another one.
        #expect(chats.attachmentBatchesInUse.contains(batch))
        #expect(!chats.attachmentBatchesInUse.contains(uploadID))
    }

    @Test func stagedFilesAreOnlyReusedOnTheSameComputer() {
        let staged = TaskChatStagedAttachments(paths: ["/home/sai/work/agent-s-attachments/A/0/notes.txt"],
                                               isLocal: false, destination: "localVM", batchIDs: [UUID()])
        #expect(TaskChats.stagedForRestore(staged, destination: "localVM")?.paths.count == 1)
        #expect(TaskChats.stagedForRestore(staged, destination: "remote:box:") == nil)
        #expect(TaskChats.stagedForRestore(staged, destination: "thisMac") == nil)
        #expect(TaskChats.stagedForRestore(nil, destination: "localVM") == nil)
    }

    private func withRooms(_ roomIDs: [UUID], test: (TaskChats, GuestFiles) throws -> Void) throws {
        let files = try makeFixture(roomIDs)
        defer { try? FileManager.default.removeItem(at: files.root) }
        try test(TaskChats(files: files), files)
    }

    private func makeFixture(_ roomIDs: [UUID], peers: [AgentConfig] = [],
                             primary: AgentConfig? = nil) throws -> GuestFiles {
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
                "messages": [],
                "routes": try JSONSerialization.jsonObject(with: stream.encode(routes)),
                "unfinishedRuns": 0,
                "reservedHandles": [],
            ] as [String: Any]
        }
        try JSONSerialization.data(withJSONObject: seed).write(to: root.appendingPathComponent("task-chats.json"))
        return files
    }
}

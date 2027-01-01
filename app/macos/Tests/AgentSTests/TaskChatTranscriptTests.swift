import Foundation
import Testing
import AgentSCore
@testable import AgentS

@MainActor
struct TaskChatTranscriptTests {
    @Test func unchangedHistoryReusesIndexAndEditsRefreshIt() {
        let cache = TaskChatView.TranscriptCache()
        let history = (0..<1000).map {
            TaskChatMessage(author: .user, text: String($0), transcriptOrder: 1000 - $0)
        }
        let first = cache.snapshot(history, runs: [])
        #expect(first.rows.first?.id == .message(history[999].id))
        for _ in 0..<100 { _ = cache.snapshot(history, runs: []) }
        #expect(cache.builds == 1)
        var edited = history
        edited[3].isSteering = true
        let next = cache.snapshot(edited, runs: [])
        #expect(next.messagesByID[history[3].id]?.isSteering == true)
        #expect(cache.builds == 2)
        #expect(cache.snapshot([], runs: []).rows.isEmpty)
    }

    @Test func followConvergesAndIgnoresRoundingOverscrollAndEmptyLayouts() {
        let follow = TranscriptScrollObserver.ObserverView.followOriginY
        #expect(follow(200, 900, 400) == 500)
        #expect(follow(500, 900, 400) == nil)
        #expect(follow(499.75, 900, 400) == nil)
        #expect(follow(530, 900, 400) == nil)
        #expect(follow(0, 300, 400) == nil)
        #expect(follow(0, 900, 0) == nil)
    }
}

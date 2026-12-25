import Testing
@testable import AgentS

struct TaskChatLiveStatusTests {
    @Test func queueShowsTheReasonUnlessChoosingAnAgent() {
        let reason = "Another agent is using this computer."
        let queue = TaskChatReplyQueue(count: 1, selectingAgentFor: nil, waitingReason: reason)
        #expect(queue.statusText(isChoosing: false) == reason)
        #expect(queue.statusText(isChoosing: true) == "Choosing an agent…")
        for missing in [nil, "  "] {
            let pending = TaskChatReplyQueue(count: 1, selectingAgentFor: nil, waitingReason: missing)
            #expect(pending.statusText(isChoosing: false) == "Waiting to reply…")
        }
    }

    @Test func theStatusShowsTheLineBeingWritten() {
        #expect(TaskChatLiveStatus.line(in: "Checking the build.\nNow the tests.") == "Now the tests.")
        #expect(TaskChatLiveStatus.line(in: "Only one line") == "Only one line")
        #expect(TaskChatLiveStatus.line(in: "Done.\n\n  \n") == "Done.")
    }

    @Test func collapsedActivityUsesTheLatestRunningStepInTheCurrentTurn() {
        let request = ChatItem(id: "request", kind: .user, text: "Run the tests")
        let reply = ChatItem(id: "reply", kind: .agent, text: "Starting tests")
        let running = ChatItem(id: "running",
                               kind: .step(name: "command_execution", done: false, failed: false, output: ""),
                               text: "Terminal", toolInput: "git status && swift test")
        let done = ChatItem(id: "done", kind: .step(name: "read", done: true, failed: false, output: ""), text: "Read")
        let blank = ChatItem(id: "blank", kind: .agent, text: " \n")
        #expect(TaskChatLiveStatus.status(in: [request, reply, running, blank, done], isRunning: true) ==
                "Check Git status, then run Swift tests")
        #expect(TaskChatLiveStatus.status(in: [request, reply, done], isRunning: true) == "Thinking…")
        #expect(TaskChatLiveStatus.status(in: [request, running, reply], isRunning: true) == "Starting tests")
        #expect(TaskChatLiveStatus.status(in: [running, request], isRunning: true) == "Thinking…")
    }

    @Test func aMemberThatHasNotWrittenYetSaysWhatItIsDoing() {
        #expect(TaskChatLiveStatus.line(in: "") == "Writing reply…")
        #expect(TaskChatLiveStatus.line(in: "\n   \n") == "Writing reply…")
    }

    @Test func markdownIsStrippedSoTheRowReadsAsASentence() {
        #expect(TaskChatLiveStatus.line(in: "## What changed") == "What changed")
        #expect(TaskChatLiveStatus.line(in: "- **Verified:** 397 tests pass") == "Verified: 397 tests pass")
        #expect(TaskChatLiveStatus.line(in: "1. Read the diff") == "Read the diff")
        #expect(TaskChatLiveStatus.line(in: "> a quote") == "a quote")
        // A decimal is not a list number.
        #expect(TaskChatLiveStatus.line(in: "12.5% of the suite") == "12.5% of the suite")
    }

    @Test func aLongLineIsCutToTheWidthOfTheRow() {
        let line = TaskChatLiveStatus.line(in: String(repeating: "a", count: 400))
        #expect(line.count == TaskChatLiveStatus.limit + 1)
        #expect(line.hasSuffix("…"))
    }
}

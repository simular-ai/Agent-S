import Testing
@testable import AgentS

struct TaskChatLiveStatusTests {
    @Test func theStatusShowsTheLineBeingWritten() {
        #expect(TaskChatLiveStatus.line(in: "Checking the build.\nNow the tests.") == "Now the tests.")
        #expect(TaskChatLiveStatus.line(in: "Only one line") == "Only one line")
        #expect(TaskChatLiveStatus.line(in: "Done.\n\n  \n") == "Done.")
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

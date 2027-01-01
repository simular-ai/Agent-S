import AgentSCore
import Foundation
import Testing

/// The attribution line appended to Slack messages Agent S sends on the user's behalf.
@Suite("Slack draft footer")
struct SlackDraftFooterTests {
    @Test("The footer follows the reply after one blank line")
    func footerAfterBlankLine() {
        let text = SlackDraftFooter.compose("Thanks, looking now.", includeFooter: true)
        #expect(text == "Thanks, looking now.\n\n_Sent via Agent S_")
    }

    @Test("Trailing blank lines in the draft do not stack up before the footer")
    func trailingWhitespaceTrimmed() {
        let text = SlackDraftFooter.compose("Thanks, looking now.\n\n  \n", includeFooter: true)
        #expect(text == "Thanks, looking now.\n\n_Sent via Agent S_")
    }

    @Test("Turning the toggle off posts the reply alone")
    func toggleOffLeavesTheReplyAlone() {
        #expect(SlackDraftFooter.compose("Thanks!\n", includeFooter: false) == "Thanks!")
    }

    @Test("An empty draft never becomes a footer-only message")
    func emptyBodyStaysEmpty() {
        #expect(SlackDraftFooter.compose("   \n\n", includeFooter: true).isEmpty)
        #expect(SlackDraftFooter.compose("", includeFooter: false).isEmpty)
    }

    @Test("The footer adds no mention, because an unresolved @ name renders as broken text")
    func footerIsItalicProseNotAMention() {
        #expect(SlackDraftFooter.defaultText.hasPrefix("_") && SlackDraftFooter.defaultText.hasSuffix("_"))
        #expect(!SlackDraftFooter.defaultText.contains("<@"))
        #expect(!SlackDraftFooter.defaultText.contains("@"))
    }

    @Test("The footer counts against Slack's 4,000-character limit")
    func footerCountsTowardsTheLimit() {
        let body = String(repeating: "a", count: 4_000 - "_Sent via Agent S_".count - 2)
        #expect(SlackDraftFooter.compose(body, includeFooter: true).utf16.count == 4_000)
        #expect(SlackDraftFooter.compose(body + "aa", includeFooter: true).utf16.count > 4_000)
    }

    @Test("A custom footer is honoured and trimmed")
    func customFooter() {
        #expect(SlackDraftFooter.compose("Hi", includeFooter: true, footer: " _Sent via Agent S (draft)_ ")
                == "Hi\n\n_Sent via Agent S (draft)_")
    }
}

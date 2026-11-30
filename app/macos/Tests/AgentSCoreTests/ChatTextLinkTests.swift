import Foundation
import Testing
@testable import AgentSCore

/// The chat's fallback path renders an `AttributedString`, so it links bare addresses there rather
/// than in markdown nodes. These cover the cases where doing that could hijack text the markdown
/// already gave a meaning of its own.
@Suite("Chat text links")
struct ChatTextLinkTests {
    private func parsedMarkdown(_ markdown: String) throws -> AttributedString {
        try AttributedString(markdown: markdown,
            options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))
    }

    /// Every text run and the destination it opens, if any.
    private func runs(_ content: AttributedString) -> [(text: String, url: String?)] {
        content.runs.map { (String(content[$0.range].characters), $0.link?.absoluteString) }
    }

    private func link(for text: String, in content: AttributedString) -> String? {
        runs(content).first { $0.text == text }?.url
    }

    // MARK: - Adding links

    @Test func linksABareAddressInProse() {
        let content = ChatURLDetector.addingLinks(to: AttributedString("See https://agent-s.ai/docs for more"))
        #expect(link(for: "https://agent-s.ai/docs", in: content) == "https://agent-s.ai/docs")
        #expect(link(for: "See ", in: content) == nil)
        #expect(link(for: " for more", in: content) == nil)
    }

    @Test func leavesTheSentencesPunctuationOutsideTheLink() {
        let content = ChatURLDetector.addingLinks(to: AttributedString("Read https://agent-s.ai."))
        #expect(link(for: "https://agent-s.ai", in: content) == "https://agent-s.ai")
        #expect(link(for: ".", in: content) == nil)
    }

    @Test func spellsOutTheSchemeForABareWWWAddress() {
        let content = ChatURLDetector.addingLinks(to: AttributedString("at www.agent-s.ai"))
        #expect(link(for: "www.agent-s.ai", in: content) == "https://www.agent-s.ai")
    }

    @Test func leavesTextWithoutAddressesUnchanged() {
        let content = ChatURLDetector.addingLinks(to: AttributedString("2 * 3 and snake_case and ~/Workspace"))
        #expect(runs(content).allSatisfy { $0.url == nil })
    }

    // MARK: - Text the markdown already gave a meaning

    @Test func keepsAMarkdownLinksOwnDestination() throws {
        // The label is a bare address, but the link's destination is what the markdown says.
        let markdown = "[https://a.example/doc](https://b.example/doc)"
        let content = ChatURLDetector.addingLinks(to: try parsedMarkdown(markdown))
        #expect(link(for: "https://a.example/doc", in: content) == "https://b.example/doc")
    }

    @Test func keepsAMarkdownLinkWhoseLabelHoldsAnAddress() throws {
        let markdown = "[the docs at https://a.example](https://b.example)"
        let content = ChatURLDetector.addingLinks(to: try parsedMarkdown(markdown))
        #expect(runs(content).allSatisfy { $0.url == nil || $0.url == "https://b.example" })
        #expect(runs(content).contains { $0.url == "https://b.example" })
    }

    @Test func leavesAddressesInInlineCodeLiteral() throws {
        let markdown = "Run `curl https://api.example/v1` now"
        let content = ChatURLDetector.addingLinks(to: try parsedMarkdown(markdown))
        #expect(link(for: "curl https://api.example/v1", in: content) == nil)
        #expect(runs(content).allSatisfy { $0.url == nil })
    }

    @Test func linksProseAddressesWhileKeepingCodeAndLinksIntact() throws {
        let markdown = "See https://a.example, `https://code.example`, and [docs](https://b.example)."
        let content = ChatURLDetector.addingLinks(to: try parsedMarkdown(markdown))
        #expect(link(for: "https://a.example", in: content) == "https://a.example")
        #expect(link(for: "https://code.example", in: content) == nil)
        #expect(link(for: "docs", in: content) == "https://b.example")
    }
}

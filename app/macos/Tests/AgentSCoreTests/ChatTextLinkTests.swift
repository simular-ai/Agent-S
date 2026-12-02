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

    @Test(arguments: [
        ("/tmp/Agent S Dev.app", "/tmp/Agent S Dev.app"),
        ("/tmp/Report%20%231%20(日本語).md", "/tmp/Report #1 (日本語).md"),
        ("/tmp/src/ChatView.swift:42", "/tmp/src/ChatView.swift"),
        ("/tmp/src/ChatView.swift:42:7", "/tmp/src/ChatView.swift"),
        ("/tmp/Archive%3A42", "/tmp/Archive:42"),
        ("/tmp/folder:123/README.md", "/tmp/folder:123/README.md"),
        ("~/Workspace/README.md", FileManager.default.homeDirectoryForCurrentUser.path + "/Workspace/README.md"),
    ])
    func resolvesMarkdownPathsAsFileURLs(destination: String, path: String) {
        let url = ChatURLDetector.localFileURL(for: destination)
        #expect(url?.isFileURL == true)
        #expect(url?.path == path)
    }

    @Test(arguments: ["https://example.com/README.md", "//example.com/README.md",
                      "file:///tmp/README.md", "docs/README.md", "#heading"])
    func onlyConvertsAbsoluteLocalPathDestinations(destination: String) {
        #expect(ChatURLDetector.localFileURL(for: destination) == nil)
    }

    @Test func normalizesPathLinksInFallbackMarkdown() throws {
        let markdown = "[**App**](</tmp/Agent S Dev.app>) [Source](/tmp/ChatView.swift:42) [Web](https://example.com)"
        let content = ChatURLDetector.normalizingFileLinks(in: try parsedMarkdown(markdown))
        #expect(link(for: "App", in: content) == "file:///tmp/Agent%20S%20Dev.app")
        #expect(link(for: "Source", in: content) == "file:///tmp/ChatView.swift")
        #expect(link(for: "Web", in: content) == "https://example.com")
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

import Testing
@testable import AgentSCore

@Suite("Sidebar previews")
struct PlainTextPreviewTests {
    @Test func dropsEmphasisMarkers() {
        #expect(PlainTextPreview.line("**Hard call first:** you don't have to") == "Hard call first: you don't have to")
        #expect(PlainTextPreview.line("**Current run rate: ~128/day**") == "Current run rate: ~128/day")
        #expect(PlainTextPreview.line("*slow* and _also_ slow") == "slow and also slow")
    }

    @Test func keepsWordsUnderMarkers() {
        #expect(PlainTextPreview.line("Use `swift build` then `swift test`") == "Use swift build then swift test")
        #expect(PlainTextPreview.line("~~old~~ new") == "old new")
        #expect(PlainTextPreview.line("## Summary\nDone.") == "Summary Done.")
        #expect(PlainTextPreview.line("- one\n- two") == "one two")
        #expect(PlainTextPreview.line("1. one\n2. two") == "one two")
        #expect(PlainTextPreview.line("> quoted") == "quoted")
    }

    @Test func linksKeepTheirLabel() {
        #expect(PlainTextPreview.line("See [the docs](https://example.com/a) for more") == "See the docs for more")
        #expect(PlainTextPreview.line("[**bold link**](https://example.com)") == "bold link")
        #expect(PlainTextPreview.line("<https://example.com>") == "https://example.com")
        #expect(PlainTextPreview.line("a <br> b") == "a b")
    }

    @Test func dropsImageSyntax() {
        #expect(PlainTextPreview.line("![shot](/tmp/a.png) fixed") == "fixed")
    }

    @Test func leavesLiteralPunctuationAlone() {
        // snake_case, URLs, paths and arithmetic are not markdown.
        #expect(PlainTextPreview.line("call load_balancer_config first") == "call load_balancer_config first")
        #expect(PlainTextPreview.line("open ~/Workspace/Agent-S") == "open ~/Workspace/Agent-S")
        #expect(PlainTextPreview.line("2 * 3 = 6") == "2 * 3 = 6")
        #expect(PlainTextPreview.line("C:\\Users\\ang") == "C:\\Users\\ang")
    }

    @Test func oneLineOfText() {
        #expect(PlainTextPreview.line("first line\n\nsecond line") == "first line second line")
        #expect(PlainTextPreview.line("   ") == "")
        #expect(PlainTextPreview.line("```\nlet a = 1\n```") == "let a = 1")
    }

    @Test func truncatesLongText() {
        let line = PlainTextPreview.line(String(repeating: "word ", count: 400))
        #expect(line.count <= PlainTextPreview.textLimit + 1)
        #expect(line.hasSuffix("…"))
    }
}

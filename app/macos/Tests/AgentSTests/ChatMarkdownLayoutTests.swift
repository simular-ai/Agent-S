import AppKit
import SwiftUI
import Testing
@testable import AgentS

@MainActor
struct ChatMarkdownLayoutTests {
    @Test func repeatedWidthProposalsKeepTheVisibleReplyInsideItsRow() throws {
        let markdown = Array(repeating: "A long **Markdown reply** should wrap to fit the transcript. " +
            "Its last line should stay above the following message.", count: 12).joined(separator: "\n\n")
        let wide: CGFloat = 520
        let narrow: CGFloat = 260
        let host = NSHostingView(rootView: Fixture(markdown: markdown, width: wide, otherWidth: narrow))
        let window = NSWindow(contentRect: NSRect(x: -4000, y: -4000, width: wide, height: 1200),
                              styleMask: .borderless, backing: .buffered, defer: false)
        window.contentView = host
        defer { window.contentView = nil }

        func checkRow(width: CGFloat, otherWidth: CGFloat) throws -> CGFloat {
            host.rootView = Fixture(markdown: markdown, width: width, otherWidth: otherWidth)
            let size = host.fittingSize
            window.setContentSize(size)
            host.layoutSubtreeIfNeeded()

            let text = try #require(textViews(in: host).first { view in
                !view.isHiddenOrHasHiddenAncestor && view.string.hasPrefix("A long Markdown reply")
                    && abs(view.frame.width - width) < 1
            })
            let rowHeight = size.height - Fixture.nextRowHeight
            #expect(rowHeight > 0)
            let container = try #require(text.textLayoutManager?.textContainer)
            #expect(abs(container.size.width - width) < 1)
            #expect(abs(text.intrinsicContentSize.height - rowHeight) <= 1)
            return rowHeight
        }

        let wideHeight = try checkRow(width: wide, otherWidth: narrow)
        let narrowHeight = try checkRow(width: narrow, otherWidth: wide)
        let restoredHeight = try checkRow(width: wide, otherWidth: narrow)
        #expect(narrowHeight > wideHeight)
        #expect(restoredHeight == wideHeight)
    }

    @Test func tablesStackIndependentlyAndReturnToColumnsWhenResized() throws {
        // This path fits at 520 pt in the body font and needs more room in the code font.
        let path = "src/" + String(repeating: "iiii/", count: 12) + "File"
        let markdown = """
            Table examples

            | Item | Count |
            | --- | --- |
            | Notes | 3 |

            | Worktree | Branch | Commits | Changes |
            | --- | --- | --- | --- |
            | Review | [feature/tables](https://example.com/change) | 2 | `\(path)` |

            Follow-up text
            """
        let host = NSHostingView(rootView: Fixture(markdown: markdown, width: 520, otherWidth: 820))
        let window = NSWindow(contentRect: NSRect(x: -4000, y: -4000, width: 520, height: 500),
                              styleMask: .borderless, backing: .buffered, defer: false)
        window.contentView = host
        defer { window.contentView = nil }

        for (width, otherWidth, stacked): (CGFloat, CGFloat, Bool) in [
            (520, 820, true), (820, 520, false), (520, 820, true)
        ] {
            host.rootView = Fixture(markdown: markdown, width: width, otherWidth: otherWidth)
            let size = host.fittingSize
            window.setContentSize(size)
            host.layoutSubtreeIfNeeded()

            let text = try #require(textViews(in: host).first { view in
                !view.isHiddenOrHasHiddenAncestor && view.string.hasPrefix("Table examples")
                    && abs(view.frame.width - width) < 1
            })
            #expect(text.string.contains("Item\tCount"))
            #expect(text.string.contains(stacked ? "Changes: \(path)" : "Worktree\tBranch\tCommits\tChanges"))
            #expect(text.string.contains("Worktree\tBranch") != stacked)
            #expect(text.string.hasSuffix("Follow-up text"))

            let storage = try #require(text.textContentStorage?.textStorage)
            let branchRange = (text.string as NSString).range(of: "feature/tables")
            let pathRange = (text.string as NSString).range(of: path)
            try #require(branchRange.location != NSNotFound && pathRange.location != NSNotFound)
            let link = storage.attribute(.link, at: branchRange.location, effectiveRange: nil) as? URL
            #expect(link?.absoluteString == "https://example.com/change")
            let code = storage.attribute(.font, at: pathRange.location, effectiveRange: nil) as? NSFont
            #expect(code == .monospacedSystemFont(ofSize: 12, weight: .regular))
            #expect(abs(text.intrinsicContentSize.height - (size.height - Fixture.nextRowHeight)) <= 1)
        }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true",
                   "Dragging an offscreen NSSplitView needs a window server to lay out text. See PR #473."))
    func resizingSplitViewKeepsTheFollowingMessageCloseToTheCodeBlock() async throws {
        let paragraphs = Array(repeating: String(repeating: "Example prose for the chat transcript. ", count: 5),
                               count: 20).joined(separator: "\n\n")
        let code = String(repeating: "Some example text with a literal \\n marker in the string. ", count: 24)
        // An inline fence after the long code line leaves the final paragraph inside the block.
        let markdown = "A code example\n\n" + paragraphs + "\n\n```text\n" + code + "```\n\n"
            + String(repeating: "This is a final line in the reply. ", count: 8)
        let host = NSHostingView(rootView: SplitFixture(markdown: markdown))
        let window = NSWindow(contentRect: NSRect(x: -4000, y: -4000, width: 1100, height: 900),
                              styleMask: .borderless, backing: .buffered, defer: false)
        window.contentView = host
        defer { window.contentView = nil }
        host.layoutSubtreeIfNeeded()
        let split = try #require(splitView(in: host))

        var heights: [CGFloat] = []
        for width: CGFloat in [660, 400, 590, 400, 660] {
            split.setPosition(width, ofDividerAt: 0)
            func visibleReply() -> NSTextView? {
                textViews(in: host).first { view in
                    !view.isHiddenOrHasHiddenAncestor && view.string.hasPrefix("A code example")
                        && abs(view.frame.width - (width - SplitFixture.horizontalInsets)) <= 2
                }
            }
            let deadline = ContinuousClock.now + .seconds(2)
            repeat {
                try await Task.sleep(for: .milliseconds(15))
                host.layoutSubtreeIfNeeded()
            } while visibleReply() == nil && ContinuousClock.now < deadline
            let text = try #require(visibleReply())
            let scroll = try #require(text.enclosingScrollView)
            let document = try #require(scroll.documentView)
            let manager = try #require(text.textLayoutManager)
            var rendered: CGFloat = 0
            manager.enumerateTextLayoutFragments(from: manager.documentRange.location, options: [.ensuresLayout]) {
                rendered = max(rendered, $0.layoutFragmentFrame.maxY)
                return true
            }
            // The space outside the text is the header, row insets, copy button, and next message.
            let surroundingHeight = document.bounds.height - SplitFixture.bottomPadding - rendered
            #expect((50...85).contains(surroundingHeight))
            heights.append(rendered)
        }
        #expect(heights[1] > heights[0])
        #expect(heights[1] == heights[3])
        #expect(heights[0] == heights[4])
    }

    private func splitView(in view: NSView) -> NSSplitView? {
        (view as? NSSplitView) ?? view.subviews.lazy.compactMap { splitView(in: $0) }.first
    }

    private struct SplitFixture: View {
        static let horizontalInsets: CGFloat = 24 * 2 + 28 + 8 + 10 * 2
        static let bottomPadding: CGFloat = 400

        let markdown: String

        var body: some View {
            HSplitView {
                TaskChatTranscriptScroll(sendRevision: 0, canFollow: true) { _, _ in
                    LazyVStack(alignment: .leading, spacing: 0) {
                        HStack(alignment: .top, spacing: 8) {
                            Circle().frame(width: 28, height: 28)
                            VStack(alignment: .leading, spacing: 5) {
                                HStack {
                                    Text("Agent")
                                    Spacer()
                                }
                                ChatReplyContent(text: markdown, messageID: "code")
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 8)
                        }
                        Text("Following message").frame(height: 20)
                    }
                    .padding(.horizontal, 24)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.bottom, Self.bottomPadding)
                }
                .frame(minWidth: 380, maxWidth: .infinity)

                Color.clear.frame(minWidth: 310, maxWidth: .infinity)
            }
        }
    }

    private func textViews(in view: NSView) -> [NSTextView] {
        if let text = view as? NSTextView { return [text] }
        return view.subviews.flatMap { textViews(in: $0) }
    }

    private struct Fixture: View {
        static let nextRowHeight: CGFloat = 20

        let markdown: String
        let width: CGFloat
        let otherWidth: CGFloat

        var body: some View {
            VStack(alignment: .leading, spacing: 0) {
                WidthProbes(width: width, otherWidth: otherWidth) {
                    ChatMarkdown(markdown: markdown)
                }
                Text("Following message").frame(height: Self.nextRowHeight)
            }
            .frame(width: width)
        }
    }

    private struct WidthProbes: Layout {
        let width: CGFloat
        let otherWidth: CGFloat

        func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
            let reply = subviews[0]
            let current = ProposedViewSize(width: width, height: nil)
            _ = reply.sizeThatFits(current)
            _ = reply.sizeThatFits(ProposedViewSize(width: otherWidth, height: nil))
            return reply.sizeThatFits(current)
        }

        func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
            subviews[0].place(at: bounds.origin, anchor: .topLeading,
                              proposal: ProposedViewSize(width: width, height: bounds.height))
        }
    }
}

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

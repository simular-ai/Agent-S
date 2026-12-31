import AppKit
import SwiftUI
import Testing
@testable import AgentS

@MainActor
struct TranscriptResizeTests {
    @Test func exactWidthAfterDrag() {
        let drag = TranscriptWidth(resizing: true)
        let settled = TranscriptWidth(resizing: false)
        #expect(drag.width(591.5) == 576)
        #expect(settled.width(591.5) == 591.5)
        #expect(drag.width(12) == 12)
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["RESIZE_FIXTURE"] == "1"))
    func longTranscript() throws {
        for start in [760, 1080] {
            for trial in 0..<10 {
                let dragging = !trial.isMultiple(of: 2)
                let host = NSHostingView(rootView: Fixture(dragging: dragging))
                let window = NSWindow(contentRect: NSRect(x: -4000, y: -4000, width: start, height: 740),
                                      styleMask: .borderless, backing: .buffered, defer: false)
                window.contentView = host
                defer { window.contentView = nil }
                host.layoutSubtreeIfNeeded()
                let elapsed = ContinuousClock().measure {
                    for step in 1...60 {
                        window.setContentSize(.init(width: start - step * 3, height: 740))
                        host.layoutSubtreeIfNeeded()
                    }
                }
                print("Resize fixture start=\(start) bucketed=\(dragging) 60 steps \(elapsed)")
                host.rootView = Fixture(dragging: false)
                host.layoutSubtreeIfNeeded()
                let expected = CGFloat(min(start - 180, 820) - 48)
                func visible(_ view: NSView) -> Bool {
                    if let text = view as? NSTextView, !text.isHiddenOrHasHiddenAncestor,
                       abs(text.frame.width - expected) < 1 { return true }
                    return view.subviews.contains { visible($0) }
                }
                #expect(visible(host))
            }
        }
    }

    private struct Fixture: View {
        let dragging: Bool
        var body: some View {
            ScrollView {
                TranscriptWidth(resizing: dragging) {
                    LazyVStack(alignment: .leading, spacing: 12) {
                        ForEach(0..<200, id: \.self) { index in
                            ChatMarkdown(markdown: "**Reply \(index)**\n\n" +
                                String(repeating: "A paragraph of text wrapping across the window. ", count: 5))
                        }
                    }.padding(.horizontal, 24)
                }.frame(maxWidth: 820).frame(maxWidth: .infinity)
            }
        }
    }
}

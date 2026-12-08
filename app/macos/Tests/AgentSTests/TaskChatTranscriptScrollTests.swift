import AppKit
import SwiftUI
import Testing
@testable import AgentS

@MainActor
struct TaskChatTranscriptScrollTests {
    @Test(arguments: [ColorScheme.light, .dark])
    func sendingFromHistoryKeepsMessageAndLiveReplyVisible(_ scheme: ColorScheme) async throws {
        let transcript = Transcript()
        let frame = CGRect(x: -4000, y: -4000, width: 420, height: 180)
        let window = NSWindow(contentRect: frame, styleMask: .borderless, backing: .buffered, defer: false)
        let host = NSHostingView(rootView: Fixture(transcript: transcript).environment(\.colorScheme, scheme))
        window.contentView = host
        defer { window.contentView = nil }

        func waitForLayout(at location: SourceLocation = #_sourceLocation, _ condition: () -> Bool) async throws {
            let deadline = ContinuousClock.now + .seconds(2)
            repeat {
                try await Task.sleep(for: .milliseconds(15))
                host.layoutSubtreeIfNeeded()
                if condition() { return }
            } while ContinuousClock.now < deadline
            try #require(condition(), sourceLocation: location)
        }

        host.layoutSubtreeIfNeeded()
        let scrollView = try #require(findScrollView(in: host))
        let document = try #require(scrollView.documentView)
        func atBottom() -> Bool {
            abs(document.bounds.maxY - scrollView.contentView.bounds.maxY) <= 1
        }

        try await waitForLayout { atBottom() && scrollView.contentView.bounds.minY > 300 }
        let historyOffset = scrollView.contentView.bounds.minY - 300
        scrollView.contentView.scroll(to: CGPoint(x: 0, y: historyOffset))
        scrollView.reflectScrolledClipView(scrollView.contentView)
        NotificationCenter.default.post(name: NSScrollView.didLiveScrollNotification, object: scrollView)

        // The send and the creation of its live row are published in the same update.
        transcript.update = Update(sent: true, replyHeight: 34)
        try await waitForLayout {
            atBottom() && transcript.sentFrame.minY >= 0 &&
                transcript.sentFrame.height > 0 && transcript.liveFrame.height > 0 &&
                transcript.liveFrame.maxY <= scrollView.contentView.bounds.height
        }

        transcript.update.replyHeight = 360
        try await waitForLayout {
            atBottom() && transcript.liveFrame.height == 360 &&
                transcript.liveFrame.maxY > 0 && transcript.liveFrame.maxY <= scrollView.contentView.bounds.height
        }

        let replyBottom = transcript.liveFrame.maxY
        let readingOffset = scrollView.contentView.bounds.minY - 120
        scrollView.contentView.scroll(to: CGPoint(x: 0, y: readingOffset))
        scrollView.reflectScrolledClipView(scrollView.contentView)
        NotificationCenter.default.post(name: NSScrollView.didLiveScrollNotification, object: scrollView)
        try await waitForLayout { abs(transcript.liveFrame.maxY - replyBottom - 120) <= 1 }
        let previousHeight = document.bounds.height
        transcript.update.replyHeight = 460
        try await waitForLayout { document.bounds.height >= previousHeight + 99 }
        #expect(abs(scrollView.contentView.bounds.minY - readingOffset) <= 1)
    }

    @Test func anOffsetPastTheEndIsPulledBackIntoTheTranscript() async throws {
        let transcript = Transcript()
        let window = NSWindow(contentRect: CGRect(x: -4000, y: -4000, width: 420, height: 180),
                              styleMask: .borderless, backing: .buffered, defer: false)
        let host = NSHostingView(rootView: Fixture(transcript: transcript))
        window.contentView = host
        defer { window.contentView = nil }

        let deadline = ContinuousClock.now + .seconds(2)
        host.layoutSubtreeIfNeeded()
        let scrollView = try #require(findScrollView(in: host))
        let document = try #require(scrollView.documentView)
        while document.bounds.height <= scrollView.contentView.bounds.height + 100, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(15))
            host.layoutSubtreeIfNeeded()
        }
        let limit = document.bounds.height - scrollView.contentView.bounds.height
        try #require(limit > 100)

        // What an over-estimated bottom anchor leaves behind: the clip view past the document.
        scrollView.contentView.scroll(to: CGPoint(x: 0, y: limit + 400))
        scrollView.reflectScrolledClipView(scrollView.contentView)
        host.layoutSubtreeIfNeeded()

        #expect(scrollView.contentView.bounds.minY <= limit + 1)
        #expect(scrollView.contentView.bounds.minY >= 0)
    }

    private func findScrollView(in view: NSView) -> NSScrollView? {
        (view as? NSScrollView) ?? view.subviews.lazy.compactMap { findScrollView(in: $0) }.first
    }

    private struct Update {
        var sent = false
        var replyHeight: CGFloat = 0
    }

    private final class Transcript: ObservableObject {
        @Published var update = Update()
        var sentFrame = CGRect.zero
        var liveFrame = CGRect.zero
    }

    private struct Fixture: View {
        @ObservedObject var transcript: Transcript

        var body: some View {
            TaskChatTranscriptScroll(sendRevision: transcript.update.sent ? 1 : 0, canFollow: true) { _, _ in
                LazyVStack(alignment: .leading, spacing: 12) {
                    ForEach(0..<90) { index in
                        Text("Earlier message \(index)").frame(height: index.isMultiple(of: 2) ? 15 : 70)
                    }
                    if transcript.update.sent {
                        Text("Sent message").frame(height: 36)
                            .onGeometryChange(for: CGRect.self) { $0.frame(in: .scrollView(axis: .vertical)) }
                                action: { transcript.sentFrame = $0 }
                        Text("Active reply").frame(height: transcript.update.replyHeight, alignment: .bottom)
                            .onGeometryChange(for: CGRect.self) { $0.frame(in: .scrollView(axis: .vertical)) }
                                action: { transcript.liveFrame = $0 }
                    }
                }
                .padding(.vertical, 16)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}

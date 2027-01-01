import SwiftUI

struct TaskChatTranscriptScroll<Content: View>: View {
    let sendRevision: Int
    let canFollow: Bool
    @ViewBuilder let content: (ScrollViewProxy, @escaping () -> Void) -> Content

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var followsLatest = true
    @State private var showsJumpToLatest = false

    private static var nearBottom: CGFloat { 40 }
    private enum Anchor { case bottom }

    var body: some View {
        ScrollViewReader { proxy in
            anchoredScrollView {
                VStack(spacing: 0) {
                    content(proxy) { followsLatest = false }
                    // Keep the scroll target outside the lazy rows, including newly inserted replies.
                    Color.clear.frame(height: 1).id(Anchor.bottom).accessibilityHidden(true)
                }
                .background(TranscriptScrollObserver(followLatest: { followsLatest && canFollow }) { scrollView in
                    if let document = scrollView.documentView {
                        followsLatest = document.bounds.maxY - scrollView.contentView.bounds.maxY <= Self.nearBottom
                    }
                })
                .onGeometryChange(for: Bool.self) { geometry in
                    let space = NamedCoordinateSpace.scrollView(axis: .vertical)
                    let frame = geometry.frame(in: space)
                    guard let viewport = geometry.bounds(of: space), viewport.height > 0,
                          frame.height > viewport.height else { return false }
                    let distance = frame.maxY - viewport.height
                    return distance > Self.nearBottom || distance < -0.5
                } action: { showsJumpToLatest = $0 }
            }
            .onChange(of: sendRevision) { followsLatest = true }
            .task(id: sendRevision) {
                // Only explicit sends need an identity lookup. Layout changes follow via the clip view.
                guard sendRevision > 0 else { return }
                await Task.yield()
                guard !Task.isCancelled, followsLatest, canFollow else { return }
                proxy.scrollTo(Anchor.bottom, anchor: .bottom)
            }
            .overlay(alignment: .bottom) {
                Group {
                    if showsJumpToLatest {
                        CircleButton(systemImage: "arrow.down", help: "Jump to latest message") {
                            followsLatest = true
                            withAnimation(reduceMotion ? nil : .spring(response: 0.3, dampingFraction: 0.88)) {
                                proxy.scrollTo(Anchor.bottom, anchor: .bottom)
                            }
                        }
                        .accessibilityLabel("Jump to latest message")
                        .padding(.bottom, 8)
                        .transition(.opacity)
                    }
                }
                .animation(reduceMotion ? nil : .easeInOut(duration: 0.16), value: showsJumpToLatest)
            }
        }
    }

    @ViewBuilder
    private func anchoredScrollView(@ViewBuilder content: () -> some View) -> some View {
        let scrollView = ScrollView { content() }
        if #available(macOS 15, *) {
            scrollView
                .defaultScrollAnchor(canFollow ? .bottom : nil, for: .initialOffset)
                .defaultScrollAnchor(.top, for: .sizeChanges)
        } else {
            // On macOS 14 the same anchor also controls size changes. The measured scroll
            // still opens at the bottom, and the top anchor preserves the reading position.
            scrollView.defaultScrollAnchor(.top)
        }
    }
}

import AppKit
import SwiftUI

// Keep the whole stack (including visible text and table measurements) on the same
// proposal during a drag. Always restore the exact width on mouse-up.
struct TranscriptWidth: Layout {
    let resizing: Bool

    func width(_ available: CGFloat) -> CGFloat {
        guard resizing, available.isFinite, available >= 16 else { return available }
        return (available / 16).rounded(.down) * 16
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        var inner = proposal
        inner.width = proposal.width.map(width)
        var size = subviews[0].sizeThatFits(inner)
        if let available = proposal.width, available.isFinite { size.width = available }
        return size
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        subviews[0].place(at: bounds.origin, anchor: .topLeading,
                          proposal: .init(width: width(bounds.width), height: proposal.height))
    }
}

private struct ResizeObserver: NSViewRepresentable {
    @Binding var resizing: Bool

    final class Probe: NSView {
        var change: ((Bool) -> Void)?
        override func viewWillStartLiveResize() {
            super.viewWillStartLiveResize()
            change?(true)
        }
        override func viewDidEndLiveResize() {
            super.viewDidEndLiveResize()
            change?(false)
        }
    }

    func makeNSView(context: Context) -> Probe { Probe() }
    func updateNSView(_ view: Probe, context: Context) {
        view.change = { resizing = $0 }
    }
}

extension View {
    func transcriptWidth(resizing: Binding<Bool>) -> some View {
        TranscriptWidth(resizing: resizing.wrappedValue) { self }
            .background(ResizeObserver(resizing: resizing))
    }
}

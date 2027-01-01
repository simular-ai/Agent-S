import AppKit
import SwiftUI

/// Handles composer shortcuts before AppKit dispatches them to the field editor.
struct ComposerKeyboardShortcuts: NSViewRepresentable {
    let isEnabled: Bool
    var onReturn: (() -> Void)? = nil
    let pasteImages: () -> Bool

    func makeNSView(context: Context) -> MonitorView { MonitorView() }

    func updateNSView(_ view: MonitorView, context: Context) {
        view.isEnabled = isEnabled && context.environment.isEnabled
        view.onReturn = onReturn
        view.pasteImages = pasteImages
    }

    static func dismantleNSView(_ view: MonitorView, coordinator: Void) {
        view.stopMonitoring()
    }

    final class MonitorView: NSView {
        var isEnabled = false
        var onReturn: (() -> Void)?
        var pasteImages: (() -> Bool)?
        private var monitor: Any?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            stopMonitoring()
            guard window != nil else { return }
            monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
                let handled = MainActor.assumeIsolated {
                    self?.handleShortcut(event) == true
                }
                return handled ? nil : event
            }
        }

        override func hitTest(_ point: NSPoint) -> NSView? { nil }

        func stopMonitoring() {
            guard let monitor else { return }
            NSEvent.removeMonitor(monitor)
            self.monitor = nil
        }

        private func handleShortcut(_ event: NSEvent) -> Bool {
            guard isEnabled, let window, event.window === window,
                  let editor = window.firstResponder as? NSTextView, !editor.hasMarkedText() else { return false }
            let modifiers = event.modifierFlags.intersection([.command, .shift, .option, .control])
            switch (modifiers, event.charactersIgnoringModifiers?.lowercased()) {
            case ([], "\r"), ([], "\u{3}"):
                guard let onReturn else { return false }
                // Holding Return should neither complete a second mention nor send the draft.
                if !event.isARepeat { onReturn() }
                return true
            case (.command, "v"):
                if editor.isEditable,
                   let text = ComposerClipboard.linkedText(from: .general) {
                    editor.insertText(text, replacementRange: editor.selectedRange())
                    return true
                }
                return pasteImages?() == true
            default:
                return false
            }
        }
    }
}

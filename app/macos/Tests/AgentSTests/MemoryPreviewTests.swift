import AgentSCore
import AppKit
import SwiftUI
import Testing
@testable import AgentS

@MainActor
struct MemoryPreviewTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["RESIZE_FIXTURE"] == "1"))
    func editAndReopen() async throws {
        var memory = AgentMemory()
        try memory.replaceDocument("# Heading\n\n**Initial**", scope: .private)
        func editor() -> some View {
            VStack {
                MemoryDocumentEditor(memory: memory, scope: .private) { text, restoring in
                    try memory.replaceDocument(text, scope: .private, restoring: restoring)
                }
            }.padding().frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        }
        let host = NSHostingView(rootView: editor())
        let window = NSWindow(contentRect: NSRect(x: -4000, y: -4000, width: 340, height: 540),
                              styleMask: .borderless, backing: .buffered, defer: false)
        window.contentView = host
        window.orderFront(nil)
        defer { window.orderOut(nil); window.contentView = nil }
        func settle() async throws {
            try await Task.sleep(for: .milliseconds(100))
            host.layoutSubtreeIfNeeded()
        }
        func texts(_ v: NSView) -> [NSTextView] {
            if v.isHiddenOrHasHiddenAncestor { return [] }
            if let t = v as? NSTextView { return [t] }
            return v.subviews.flatMap { texts($0) }
        }
        func click(_ x: CGFloat) throws {
            for type in [NSEvent.EventType.leftMouseDown, .leftMouseUp] {
                let event = try #require(NSEvent.mouseEvent(with: type, location: .init(x: x, y: 514),
                    modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
                    windowNumber: window.windowNumber, context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
                window.sendEvent(event)
            }
        }
        try await settle()
        #expect(texts(host).contains { $0.string.contains("Initial") && !$0.string.contains("**") })
        try click(35)
        try await settle()
        let field = try #require(texts(host).first { $0.isEditable })
        field.selectAll(nil)
        field.insertText("**Changed**", replacementRange: field.selectedRange())
        try await settle()
        try click(107)
        try await settle()
        #expect(memory.document(.private) == "**Changed**")
        let reopened = NSHostingView(rootView: editor())
        window.contentView = reopened
        try await settle()
        reopened.layoutSubtreeIfNeeded()
        #expect(texts(reopened).contains { $0.string.contains("Changed") && !$0.string.contains("**") })
    }
}

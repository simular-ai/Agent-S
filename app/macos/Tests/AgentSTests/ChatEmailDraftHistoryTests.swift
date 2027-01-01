import AgentSCore
import AppKit
import SwiftUI
import Testing
@testable import AgentS

@Test func transcriptOnlySelectsItsNewestAssistantDraftForEditing() {
    let draft = ChatEmailDraft(recipients: "", subject: "Subject", body: "Body")
    let reply = "```openui\n\(draft.openUISource)\n```"
    let items = [
        ChatItem(id: "first", kind: .agent, text: reply),
        ChatItem(id: "second", kind: .agent, text: "Here is the draft.\n\n\(reply)\n\nA note about the wording."),
        ChatItem(id: "regular", kind: .agent, text: "Regular reply"),
        ChatItem(id: "user", kind: .user, text: reply),
        ChatItem(id: "incomplete", kind: .agent, text: String(reply.dropLast())),
    ]
    #expect(ChatTranscript(Array(items.prefix(1))).editableEmailDraftID == "first")
    #expect(ChatTranscript(items).editableEmailDraftID == "second")
    #expect(ChatTranscript(Array(items.suffix(3))).editableEmailDraftID == nil)
}

@MainActor
@Test func emailDraftCardAppearsBetweenNotesWithAnEditableBody() async throws {
    let intro = "Here is the draft."
    let note = "A note about the wording."
    let draft = ChatEmailDraft(recipients: "recipient@example.test", subject: "Subject",
                               body: "Hello,\n\nEmail body")
    let text = "\(intro)\n\n```openui\n\(draft.openUISource)\n```\n\n\(note)"
    let window = NSWindow(contentRect: NSRect(x: -4000, y: -4000, width: 520, height: 480),
                          styleMask: .borderless, backing: .buffered, defer: false)
    let host = NSHostingView(rootView: ChatReplyContent(
        text: text, messageID: UUID().uuidString, isEmailDraftEditable: true
    ))
    window.contentView = host
    defer { window.contentView = nil }

    func visibleTextViews(in view: NSView) -> [NSTextView] {
        guard !view.isHidden else { return [] }
        if let text = view as? NSTextView { return [text] }
        return view.subviews.flatMap { visibleTextViews(in: $0) }
    }

    let deadline = ContinuousClock.now + .seconds(2)
    var views: [NSTextView] = []
    repeat {
        host.layoutSubtreeIfNeeded()
        views = visibleTextViews(in: host)
        if views.contains(where: { $0.isEditable && $0.string == draft.body }) { break }
        try await Task.sleep(for: .milliseconds(15))
    } while ContinuousClock.now < deadline

    let before = try #require(views.first { $0.string.trimmingCharacters(in: .whitespacesAndNewlines) == intro })
    let editor = try #require(views.first { $0.isEditable && $0.string == draft.body })
    let after = try #require(views.first { $0.string.trimmingCharacters(in: .whitespacesAndNewlines) == note })
    func distanceFromTop(_ view: NSView) -> CGFloat {
        let y = view.convert(view.bounds, to: host).midY
        return host.isFlipped ? y : host.bounds.maxY - y
    }
    #expect(distanceFromTop(before) < distanceFromTop(editor))
    #expect(distanceFromTop(editor) < distanceFromTop(after))
}

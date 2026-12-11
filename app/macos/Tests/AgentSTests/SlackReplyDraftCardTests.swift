import AgentSCore
import AppKit
import SwiftUI
import Testing
@testable import AgentS

@MainActor
@Test func shortSlackReplyDraftAndSentMessageStayCompact() throws {
    let reply = "Thanks, I’ll take a look."
    let draft = try #require(ChatSlackReplyDraft(reply: """
    ```openui
    root = SlackReplyDraft("T123", "U123", "C123", "1735689600.000100", "\(reply)")
    ```
    """))
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let runtime = SlackRuntime(directory: directory, actionItems: ActionItems(file: directory.appendingPathComponent("actions.json")))
    let draftID = UUID().uuidString
    let sentID = UUID().uuidString
    let preferences = try #require(UserDefaults(suiteName: sentID))
    preferences.set("1735689610.000100", forKey: SlackDraftEdits.sentKey(sentID))
    defer { preferences.removePersistentDomain(forName: sentID) }

    let editable = NSHostingView(rootView: SlackReplyDraftEditor(runtime: runtime, draft: draft, messageID: draftID)
        .defaultAppStorage(preferences).frame(width: 320))
    let sent = NSHostingView(rootView: SlackReplyDraftEditor(runtime: runtime, draft: draft, messageID: sentID)
        .defaultAppStorage(preferences).frame(width: 320))

    #expect(editable.fittingSize.height < 150)
    #expect(sent.fittingSize.height < editable.fittingSize.height)
}

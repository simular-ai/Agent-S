import AgentSCore
import Testing
@testable import AgentS

@Test func transcriptOnlySelectsItsNewestAssistantDraftForEditing() {
    let draft = ChatEmailDraft(recipients: "", subject: "Subject", body: "Body")
    let reply = "```openui\n\(draft.openUISource)\n```"
    let items = [
        ChatItem(id: "first", kind: .agent, text: reply),
        ChatItem(id: "second", kind: .agent, text: reply),
        ChatItem(id: "regular", kind: .agent, text: "Regular reply"),
        ChatItem(id: "user", kind: .user, text: reply),
        ChatItem(id: "incomplete", kind: .agent, text: String(reply.dropLast())),
    ]
    #expect(ChatTranscript(Array(items.prefix(1))).editableEmailDraftID == "first")
    #expect(ChatTranscript(items).editableEmailDraftID == "second")
    #expect(ChatTranscript(Array(items.suffix(3))).editableEmailDraftID == nil)
}

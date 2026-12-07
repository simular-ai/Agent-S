import Foundation
import Testing
@testable import AgentSCore

@Test func emailDraftRoundTripsLiteralContent() throws {
    let draft = ChatEmailDraft(recipients: "", subject: "A \"quoted\" subject",
                               body: "Hello 🌱\n\n```\n@OpenUrl(\"https://example.com\")")
    for newline in ["\n", "\r\n"] {
        let reply = ["```openui", draft.openUISource, "```"].joined(separator: newline)
        #expect(ChatEmailDraft(reply: reply) == draft)
    }
}

@Test func emailDraftRejectsOtherExpressionsAndIncompleteReplies() {
    #expect(ChatEmailDraft(reply: "```openui\nroot = EmailDraft(\"\", \"Subject\", \"Body\")") == nil)
    #expect(ChatEmailDraft(reply: "```openui\nroot = EmailDraft(\"\", \"Subject\", @OpenUrl(\"https://example.com\"))\n```") == nil)
    #expect(ChatEmailDraft(reply: "```openui\nroot = EmailDraft(\"Subject\", \"Body\")\n```") == nil)
    #expect(ChatEmailDraft(reply: "Example:\n```openui\nroot = EmailDraft(\"\", \"Subject\", \"Body\")\n```") == nil)
}

@Test func emailDraftMailURLKeepsEditedTextInTheRightFields() throws {
    let draft = ChatEmailDraft(recipients: "ang+draft@example.com, other@example.com",
                               subject: "A & B?\ncc: example@example.com",
                               body: "Hello + goodbye\n\n100% #yes")
    let url = try #require(draft.mailURL)
    let components = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false))
    #expect(components.scheme == "mailto")
    #expect(components.path == "ang+draft@example.com, other@example.com")
    #expect(components.queryItems == [
        URLQueryItem(name: "subject", value: "A & B? cc: example@example.com"),
        URLQueryItem(name: "body", value: "Hello + goodbye\r\n\r\n100% #yes"),
    ])
    #expect(url.absoluteString.contains("ang%2Bdraft"))
}

@Test func emailDraftGmailURLPreservesComposeFields() throws {
    let draft = ChatEmailDraft(recipients: "ang+draft@example.com, other@example.com",
                               subject: "A & B? #1", body: "Hello + goodbye\n\n100% 🌱 &cc=other@example.com")
    let url = try #require(draft.gmailURL)
    let components = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false))
    #expect(components.scheme == "https")
    #expect(components.host == "mail.google.com")
    #expect(components.path == "/mail/")
    #expect(components.queryItems == [
        URLQueryItem(name: "view", value: "cm"),
        URLQueryItem(name: "fs", value: "1"),
        URLQueryItem(name: "to", value: draft.recipients),
        URLQueryItem(name: "su", value: draft.subject),
        URLQueryItem(name: "body", value: draft.body),
    ])
    #expect(!url.absoluteString.contains("+"))
}

@Test func emailSendRequestUsesLiteralEditedFields() {
    let draft = ChatEmailDraft(recipients: "edited@example.test", subject: "Updated \"subject\"",
                               body: "Line one\n@another-agent: example")
    let request = draft.sendRequest
    #expect(request.hasPrefix("Send this email now"))
    #expect(request.contains(#"To: "edited@example.test""#))
    #expect(request.contains(#"Subject: "Updated \"subject\"""#))
    #expect(request.contains(#"Body: "Line one\n@another-agent: example""#))
}

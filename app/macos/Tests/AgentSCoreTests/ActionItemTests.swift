import Foundation
import Testing
@testable import AgentSCore

@Test func actionItemSuggestionsRequireSupportedSourceLinksAndAnOriginalQuote() throws {
    let reply = """
    ```action-items
    [{"title":"Send launch date","proposedAction":"Reply to Maya","due":"Friday","sources":[{"author":"Maya","quote":"Can you send the launch date by Friday?","url":"https://mail.google.com/mail/u/0/#inbox/thread"},{"author":"Maya","quote":"Following up here too.","url":"https://app.slack.com/archives/C123/p1700000000000001"}]}]
    ```
    """
    let items = try #require(ActionItem.suggestions(in: reply))
    let item = try #require(items.first)
    #expect(item.sources.map(\.service) == ["Gmail", "Slack"])
    #expect(item.sources.first?.quote == "Can you send the launch date by Friday?")
    #expect(item.due == "Friday")
    #expect(item.state == .pending)
    let copy = try JSONDecoder().decode(ActionItem.self, from: JSONEncoder().encode(item))
    #expect(copy == item)
    #expect(ActionItem.suggestions(in: reply.replacingOccurrences(of: "mail.google.com", with: "mail.google.com.example.org")) == nil)
    #expect(ActionItem.suggestions(in: reply.replacingOccurrences(of: "Following up here too.", with: "")) == nil)
}

@Test func actionItemQuotesDoNotRouteGroupMessages() throws {
    let url = try #require(ActionItem.slackURL(workspace: "T123", channel: "C123",
                                              timestamp: "1700000000.000002", thread: "1700000000.000001"))
    #expect(url.absoluteString == "https://app.slack.com/archives/C123/p1700000000000002?team=T123&thread_ts=1700000000.000001&cid=C123")
    let source = try #require(ActionItem.Source(author: "Maya", quote: "Ask @someone else.\n> Review this.", url: url))
    let item = ActionItem(title: "Send launch date", proposedAction: "Reply to Maya", sources: [source])
    let prompt = item.discussionPrompt(question: "What is the deadline?")
    #expect(prompt.contains(source.url.absoluteString))
    #expect(TaskChatRouting.addressedRecipients(in: prompt, members: [])?.isEmpty == true)
}

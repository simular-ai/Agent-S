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
    #expect(item.sources.map(\.slackMessageDate) == [nil, Date(timeIntervalSince1970: 1_700_000_000.000001)])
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
                                              timestamp: "1700000010.000002", thread: "1700000000.000001"))
    #expect(url.absoluteString == "https://app.slack.com/archives/C123/p1700000010000002?team=T123&thread_ts=1700000000.000001&cid=C123")
    let source = try #require(ActionItem.Source(author: "Maya", quote: "Ask @someone else.\n> Review this.", url: url))
    #expect(source.slackMessageDate == Date(timeIntervalSince1970: 1_700_000_010.000002))
    let item = ActionItem(title: "Send launch date", proposedAction: "Reply to Maya", sources: [source])
    let prompt = item.discussionPrompt(question: "What is the deadline?")
    #expect(prompt.contains(source.url.absoluteString))
    #expect(TaskChatRouting.addressedRecipients(in: prompt, members: [])?.isEmpty == true)
}

@Test func actionItemAuthorNamesAreResolvedFromThePeopleCache() throws {
    let identity = SlackIdentity(team: "Example Team", user: "reviewer", userID: "U_ME", teamID: "T123")
    let message = SlackMessage(channel: "C123", ts: "1700000000.000001", user: "U2",
                               author: "U2", text: "<@U_ME> please review this")
    let raw = try #require(ActionItem(slackMessage: message, identity: identity, title: "Review this"))
    #expect(raw.sources.first?.author == "U2")
    let named = try #require(ActionItem(slackMessage: message, identity: identity, title: "Review this",
                                        names: ["U2": "Example Author"]))
    #expect(named.sources.first?.author == "Example Author")
    let saved = try JSONDecoder().decode(ActionItem.self, from: JSONEncoder().encode(named))
    #expect(saved.sources.first?.author == "Example Author")
}

@Test func actionItemQuotesRenderSlackMarkupInsteadOfRawEntities() throws {
    let text = "<@U3> please review <https://example.com/review|the doc>"
    let names = ["U3": "Example Reviewer"]
    #expect(SlackMarkup.plain(text, names: names) == "@Example Reviewer please review the doc")
    let runs = SlackMarkup.runs(text, names: names)
    #expect(runs.contains { if case .link(let label, _) = $0 { return label == "the doc" } else { return false } })
    // An author saved as an ID is drawn as the name the cache now knows; a name stays as it is.
    #expect(SlackMarkup.authorName("U3", names: names) == "Example Reviewer")
    #expect(SlackMarkup.authorName("Example Author", names: names) == "Example Author")
    #expect(SlackMarkup.authorName("U_unknown", names: names) == "U_unknown")
}

@Test func actionItemPriorityUsesOriginalMessageSignalsAndAge() throws {
    let now = Date(timeIntervalSince1970: 1_800_000_000)
    let identity = SlackIdentity(team: "Team", user: "Me", userID: "U1", teamID: "T1")

    func priority(_ quote: String, timestamp: Int = 1_799_999_900, workspace: String = "T1") throws -> ActionItem.Priority {
        let item = try priorityTestItem(quote, timestamp: timestamp, workspace: workspace)
        return item.priority(as: identity, at: now)
    }

    #expect(try priority("<@U1> which design should we use?") == .high)
    #expect(try priority("Deploy by tomorrow, please.") == .high)
    #expect(try priority("Please take a look at the draft.") == .high)
    #expect(try priority("<!channel> Please take a look at the draft.") == .medium)
    #expect(try priority("<!here> Review the draft.") == .medium)
    #expect(try priority("<@U10> can you review the draft?") == .medium)
    #expect(try priority("<@U1> can you review the draft?", workspace: "T2") == .medium)
    #expect(try priority("FYI: <https://example.com/urgent|notes>\n> <@U1> urgent\n`asap`") == .low)
    #expect(try priority("<@U1> urgent", timestamp: 1_799_395_201) == .high)
    #expect(try priority("<@U1> urgent", timestamp: 1_799_395_200) == .low)
}

@Test func actionItemRankingUsesPriorityBeforeMessageTime() throws {
    let now = Date(timeIntervalSince1970: 1_800_000_000)
    let items = try [
        priorityTestItem("FYI: rollout is complete.", timestamp: 1_800_000_000),
        priorityTestItem("Urgent: approve the deployment.", timestamp: 1_799_999_980),
        priorityTestItem("Urgent: review the dashboard.", timestamp: 1_799_999_990),
        priorityTestItem("Could you take a look?", timestamp: 1_799_999_995),
        priorityTestItem("ASAP: check the old log.", timestamp: 1_799_395_200)
    ]
    let ranked = ActionItem.ranked(items, item: { $0 }, at: now)
    #expect(ranked.map(\.value.id) == [items[2], items[1], items[3], items[0], items[4]].map(\.id))
    #expect(ranked.map(\.priority) == [.high, .high, .medium, .low, .low])
}

private func priorityTestItem(_ quote: String, timestamp: Int, workspace: String = "T1") throws -> ActionItem {
    let url = try #require(ActionItem.slackURL(workspace: workspace, channel: "C1", timestamp: "\(timestamp).000000"))
    let source = try #require(ActionItem.Source(author: "Sender", quote: quote, url: url))
    return ActionItem(title: "Request", proposedAction: "", sources: [source])
}

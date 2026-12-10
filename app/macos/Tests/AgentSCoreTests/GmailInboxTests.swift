import Foundation
import Testing
@testable import AgentSCore

struct GmailInboxTests {
    @Test func decodesCLIResultsAndKeepsGmailAccountInLinks() throws {
        let json = """
        {"messages":[
          {"id":"newer","threadId":"thread-new","internalDateIso":"2026-12-09T02:00:00Z","from":"Example Sender <sender@example.com>","subject":"Lunch menu","body":"  Today's menu  "},
          {"id":"urgent","threadId":"thread-urgent","internalDateIso":"2026-12-08T18:00:00.123-08:00","subject":"Urgent: check the draft"},
          {"id":"old","threadId":"thread-old","internalDateIso":"2026-11-30T00:00:00Z","subject":"Urgent: old follow-up"},
          {"id":"invalid","threadId":"../../other"},
          {"id":"newer","threadId":"duplicate"}
        ],"nextPageToken":"more"}
        """
        let account = "inbox+test@example.com"
        let entries = try GmailInbox.entries(from: Data(json.utf8), account: account)
        #expect(entries.map(\.id) == ["newer", "urgent", "old"])

        let newer = try #require(entries.first?.item.sources.first)
        #expect(newer.author == "Example Sender <sender@example.com>")
        #expect(newer.quote == "Today's menu")
        #expect(newer.service == "Gmail")
        let link = try #require(URLComponents(url: newer.url, resolvingAgainstBaseURL: false))
        #expect(link.host == "mail.google.com")
        #expect(link.path == "/mail/")
        #expect(link.percentEncodedQuery == "authuser=inbox%2Btest%40example.com")
        #expect(link.queryItems == [URLQueryItem(name: "authuser", value: account)])
        #expect(link.fragment == "all/thread-new")

        let now = try #require(ISO8601DateFormatter().date(from: "2026-12-09T12:00:00Z"))
        let ranked = ActionItem.ranked(entries, item: { $0.item }, at: now)
        #expect(ranked.map(\.value.id) == ["urgent", "newer", "old"])
        #expect(ranked.map(\.priority) == [.high, .low, .low])
        #expect(entries[1].item.sources.first?.quote == "Urgent: check the draft")
        let urgentDate = try #require(entries[1].item.newestMessageDate)
        let newerDate = try #require(newer.receivedAt)
        #expect(abs(urgentDate.timeIntervalSince(newerDate) - 0.123) < 0.001)

        let saved = try JSONEncoder().encode(entries[1].item)
        #expect(try JSONDecoder().decode(ActionItem.self, from: saved) == entries[1].item)
    }

    @Test func handlesEmptyResultsAndLegacySources() throws {
        let entries = try GmailInbox.entries(from: Data(#"{"messages":[],"nextPageToken":""}"#.utf8),
                                            account: "inbox@example.com")
        #expect(entries.isEmpty)
        let legacy = Data(#"{"author":"Example","quote":"Please review","url":"https://mail.google.com/mail/u/0/#all/thread"}"#.utf8)
        #expect(try JSONDecoder().decode(ActionItem.Source.self, from: legacy).messageDate == nil)
        #expect(GmailInbox.accountAddress("   person+work@example.org\n") == "person+work@example.org")
        #expect(GmailInbox.accountAddress("auto") == nil)
    }
}

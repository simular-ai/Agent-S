import Foundation
import Testing
@testable import AgentSCore

@Suite("Task chat routing")
struct TaskChatTests {
    private let lead = UUID()
    private let analyst = UUID()
    private let reviewer = UUID()

    private var roster: [TaskChatMember] {
        TaskChatRouting.members(for: [(lead, "Lead"), (analyst, "Data Analyst"), (reviewer, "Reviewer")])
    }

    @Test func givesMembersUniqueHandlesAndIgnoresDuplicateIDs() {
        let members = TaskChatRouting.members(for: [
            (lead, "Réview Team"), (analyst, "REVIEW TEAM"), (reviewer, "🔍"), (lead, "Second Name"),
        ])
        #expect(members.map(\.id) == [lead, analyst, reviewer])
        #expect(members.map(\.handle) == ["review-team", "review-team-2", "bot"])
        #expect(members.map(\.name) == ["Réview Team", "REVIEW TEAM", "🔍"])
    }

    @Test func broadcastsAnUnaddressedUserMessageInRosterOrder() {
        let prompt = "Check https://example.test/@reviewer and send feedback to test@example.test."
        #expect(TaskChatRouting.userRecipients(in: prompt, members: roster) == [lead, analyst, reviewer])
        #expect(TaskChatRouting.userRecipients(in: "Hello", members: []) == [])
    }

    @Test func keepsPickedHandlesStableAcrossRenamesAndRosterEdits() {
        let initial = TaskChatRouting.members(for: [(lead, "Lead"), (analyst, "Analyst")])
        let reserved = Set(initial.map(\.handle))
        let edited = TaskChatRouting.members(for: [(analyst, "Analysis"), (reviewer, "Lead")],
                                             retaining: initial, reservedHandles: reserved)
        #expect(edited.map(\.handle) == ["analyst", "lead-2"])
        #expect(TaskChatRouting.userRecipients(in: "@lead check this", members: edited, reservedHandles: reserved) == nil)
        #expect(TaskChatRouting.userRecipients(in: "@analyst check this", members: edited, reservedHandles: reserved) == [analyst])
        #expect(TaskChatRouting.userRecipients(in: "@lead-2 check this", members: edited, reservedHandles: reserved) == [reviewer])
    }

    @Test func resolvesMultipleUserMentionsByHandleAndFullName() {
        let prompt = "Ask @REVIEWER and @Data Analyst to work together. @reviewer, please handle review."
        #expect(TaskChatRouting.userRecipients(in: prompt, members: roster) == [reviewer, analyst])
        #expect(TaskChatRouting.userRecipients(in: "Send (@data-analyst) the figures.", members: roster) == [analyst])
        #expect(TaskChatRouting.userRecipients(in: "@lead,@reviewer", members: roster) == [lead, reviewer])
    }

    @Test func refusesUnknownAndAmbiguousExplicitMentions() {
        #expect(TaskChatRouting.userRecipients(in: "Ask @unknown.", members: roster) == nil)
        #expect(TaskChatRouting.userRecipients(in: "Ask @lead and @unknown.", members: roster) == nil)
        #expect(TaskChatRouting.userRecipients(in: "Ask @leader.", members: roster) == nil)
        #expect(TaskChatRouting.userRecipients(in: "Ask @lead-other.", members: roster) == nil)
        let duplicates = TaskChatRouting.members(for: [(lead, "Review Team"), (reviewer, "Review Team")])
        #expect(TaskChatRouting.userRecipients(in: "Ask @Review Team.", members: duplicates) == nil)
        #expect(TaskChatRouting.userRecipients(in: "Ask @review-team-2.", members: duplicates) == [reviewer])
    }

    @Test func ignoresLiteralUserMentionsInCodeAndQuotes() {
        let prompt = """
        Review ``@unknown`` as an example.
        > Send this to @unknown.
        ```
        @unknown
        ```
        Send the result to @lead.
        """
        #expect(TaskChatRouting.userRecipients(in: prompt, members: roster) == [lead])
    }

    @Test func routesOnlyStandaloneBotDirectivesOutsideQuotesAndCode() {
        let reply = """
        I worked with @lead.
        "@reviewer: quoted."
        > @reviewer: another quote.
            @reviewer: indented code.
        ````text
        @reviewer: fenced code.
        ```
        @reviewer: still fenced.
        ````
        ~~~
        @reviewer: tilde fence.
        ~~~
        @REVIEWER: Review the figures.
        @data-analyst: Compare the rows.
        @reviewer: This would be a duplicate.
        @lead:
        @unknown: This bot is outside the task.
        """
        #expect(TaskChatRouting.botRecipients(in: reply, members: roster) == [reviewer, analyst])
    }

    @Test func directBotMentionCanBringBackAMemberWhoAlreadyReplied() {
        let initial = [lead: 1, analyst: 1]
        let leadReply = TaskChatRouting.followUps(in: "@data-analyst: Propose a problem.", from: lead, members: roster,
                                                  queuedUserReplies: [analyst], scheduledReplies: initial)
        #expect(leadReply.redirect == [analyst])
        #expect(leadReply.enqueue.isEmpty)

        let analystReply = TaskChatRouting.followUps(in: "@lead: Solve this independently.\n@lead: Verify it.",
                                                     from: analyst, members: roster, queuedUserReplies: [],
                                                     scheduledReplies: initial)
        #expect(analystReply.redirect.isEmpty)
        #expect(analystReply.enqueue == [lead])
        #expect(analystReply.limited.isEmpty)
    }

    @Test func followsDistinctRequestsAndLimitsBotExchanges() {
        let reply = "@lead: Check the result.\n@reviewer: Please verify."
        let plan = TaskChatRouting.followUps(in: reply, from: reviewer, members: roster, queuedUserReplies: [],
                                             scheduledReplies: [lead: 1])
        #expect(plan.redirect.isEmpty)
        #expect(plan.enqueue == [lead])

        let repeated = TaskChatRouting.followUps(in: reply, from: reviewer, members: roster, queuedUserReplies: [],
                                                 scheduledReplies: [lead: 2])
        #expect(repeated.enqueue.isEmpty)
        #expect(repeated.limited == [lead])
    }

    @Test func recognizesVisibleMentionsWithoutHighlightingLiterals() {
        let text = """
        🔍 Ask @Data Analyst and @REVIEWER. The address is lead@example.test.
        Say `@lead` and @unknown in this example.
        > Quotes like @lead.
        ~~~
        @lead: This is code.
        ~~~
        (@lead) is also here.
        """
        let ranges = TaskChatRouting.mentionRanges(in: text, members: roster)
        #expect(ranges.map { String(text[$0]) } == ["@Data Analyst", "@REVIEWER", "@lead"])
    }

    @Test func keepsSenderIdentityWhenMessagesAreSaved() throws {
        let messages = [
            TaskChatMessage(author: .user, text: "Please compare the reports."),
            TaskChatMessage(author: .bot(id: analyst, name: "Data Analyst", avatarColor: 1, avatarImage: "avatar.png"),
                            text: "The totals agree."),
            TaskChatMessage(author: .notice, text: "The task paused."),
        ]
        let saved = try JSONEncoder().encode(messages)
        #expect(try JSONDecoder().decode([TaskChatMessage].self, from: saved) == messages)
    }
}

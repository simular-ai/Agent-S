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

    @Test func storedOrderBecomesAnExplicitOrderWithoutLosingAnything() throws {
        let author = TaskChatMessage.Author.bot(id: lead, name: "Lead", avatarColor: 3, avatarImage: nil)
        let messages = [
            TaskChatMessage(author: .user, text: "first", attachmentNames: ["notes.txt"]),
            TaskChatMessage(author: author, text: "second", originalUserMessageID: UUID()),
            TaskChatMessage(author: .notice, text: "third", needsOpenRouterKey: true),
        ]
        // Every message saved by an older build has no order at all.
        #expect(messages.allSatisfy { $0.orderInTranscript == 0 })

        let numbered = TaskChatMessage.numberingInStoredOrder(messages, startingAt: 11)
        #expect(numbered.map(\.orderInTranscript) == [11, 12, 13])
        #expect(numbered.map(\.text) == ["first", "second", "third"])
        #expect(numbered[0].attachmentNames == ["notes.txt"])
        #expect(numbered[1].originalUserMessageID == messages[1].originalUserMessageID)
        #expect(numbered[2].needsOpenRouterKey == true)
        #expect(numbered[1].agentAuthorID == lead)

        // The sorted order is now the stored order, whatever order the keys were compared in.
        #expect(numbered.sorted { $0.orderInTranscript < $1.orderInTranscript }.map(\.text)
                == ["first", "second", "third"])
    }

    @Test func replyKeepsItsOriginalMessageAcrossSaveAndReload() throws {
        let original = TaskChatMessage(author: .user, text: "Review this")
        let later = TaskChatMessage(author: .user, text: "Check something else")
        let author = TaskChatMessage.Author.bot(id: lead, name: "Lead", avatarColor: nil, avatarImage: nil)
        let oldReply = TaskChatMessage(author: author, text: "Saved before quotes were supported")
        let reply = TaskChatMessage(author: author, text: "Review complete", originalUserMessageID: original.id)
        let data = try JSONEncoder().encode([original, oldReply, later, reply])
        let restored = try JSONDecoder().decode([TaskChatMessage].self, from: data)

        #expect(restored[1].originalUserMessageID == nil)
        #expect(restored.last?.originalUserMessageID == original.id)
        #expect(restored.last?.originalUserMessageID != later.id)
    }

    @Test func steeringDeliverySurvivesSaveAndReload() throws {
        let original = TaskChatMessage(author: .user, text: "Start here", transcriptOrder: 1)
        let pending = TaskChatMessage(author: .user, text: "Try this next", replyToMessageID: original.id,
                                      transcriptOrder: 2)
        var delivered = pending
        delivered.isSteering = true

        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        let legacyJSON = try encoder.encode(pending)
        let legacyFields = try #require(JSONSerialization.jsonObject(with: legacyJSON) as? [String: Any])
        #expect(legacyFields["isSteering"] == nil)
        #expect(try decoder.decode(TaskChatMessage.self, from: legacyJSON) == pending)

        let restored = try decoder.decode(TaskChatMessage.self, from: encoder.encode(delivered))
        #expect(restored == delivered)
        #expect(restored.isSteering == true)
        #expect(restored.id == pending.id)
        #expect(restored.replyToMessageID == original.id)
        #expect(restored.orderInTranscript == pending.orderInTranscript)
    }

    @Test func openRouterKeyRecoverySurvivesSaveAndReload() throws {
        let notices = [
            TaskChatMessage(author: .notice, text: "Old notice"),
            TaskChatMessage(author: .notice, text: OpenRouterAuthentication.rejectedKey, needsOpenRouterKey: true)
        ]
        let data = try JSONEncoder().encode(notices)
        let restored = try JSONDecoder().decode([TaskChatMessage].self, from: data)

        #expect(restored[0].needsOpenRouterKey == nil)
        #expect(restored[1].needsOpenRouterKey == true)
    }

    @Test func replyToAMessageSurvivesSaveAndReload() throws {
        let question = TaskChatMessage(author: .user, text: "Can you check the build?")
        let answer = TaskChatMessage(author: .bot(id: lead, name: "Lead", avatarColor: nil, avatarImage: nil),
                                     text: "Build failed at step 4")
        let followUp = TaskChatMessage(author: .user, text: "Why step 4?", replyToMessageID: answer.id)
        let legacy = TaskChatMessage(author: .user, text: "Saved before reply targets existed")
        let data = try JSONEncoder().encode([question, answer, followUp, legacy])
        let restored = try JSONDecoder().decode([TaskChatMessage].self, from: data)

        #expect(restored[2].replyToMessageID == answer.id)
        #expect(restored[1].replyToMessageID == nil)
        #expect(restored[3].replyToMessageID == nil)
        #expect(TaskChatReply.quotedMessage(for: restored[2], in: restored)?.text == "Build failed at step 4")
    }

    @Test func replyTargetIsIgnoredWhenTheMessageIsGone() {
        let stale = UUID()
        let message = TaskChatMessage(author: .user, text: "Follow up", replyToMessageID: stale)
        let room = [TaskChatMessage(author: .user, text: "Other")]

        #expect(TaskChatReply.quotedMessage(for: message, in: room) == nil)
        #expect(TaskChatReply.promptContext(for: message, in: room).isEmpty)
    }

    @Test func aQuotedReplyReachesTheQuotedAgentAndAnyoneItNames() {
        let answer = TaskChatMessage(author: .bot(id: analyst, name: "Data Analyst · Clone 2",
                                                  avatarColor: nil, avatarImage: nil), text: "Analysis complete")

        // A reply with no resolved mentions still answers only the quoted agent.
        for text in ["Why?", "", "Continue", "@removed-agent"] {
            #expect(TaskChatRouting.addressedRecipients(in: text, members: roster,
                                                        replyingTo: answer.agentAuthorID) == [analyst])
        }
        // A mention written beside the quote is asked too, with the quoted agent first.
        #expect(TaskChatRouting.addressedRecipients(in: "@reviewer: check this", members: roster,
                                                    replyingTo: answer.agentAuthorID) == [analyst, reviewer])
        #expect(TaskChatRouting.addressedRecipients(in: "Compare this with @reviewer's findings", members: roster,
                                                    replyingTo: answer.agentAuthorID) == [analyst, reviewer])
        // The quoted agent must still be in the group, whatever the text says.
        #expect(TaskChatRouting.addressedRecipients(in: "@reviewer", members: roster.filter { $0.id != analyst },
                                                    replyingTo: answer.agentAuthorID) == nil)
        let ownMessage = TaskChatMessage(author: .user, text: "Any updates?")
        #expect(TaskChatRouting.addressedRecipients(in: "@reviewer", members: roster,
                                                    replyingTo: ownMessage.agentAuthorID) == [reviewer])
    }

    @Test func quotedAgentCanHandOffToABusyMember() throws {
        let quoted = TaskChatMessage(author: .bot(id: analyst, name: "Data Analyst", avatarColor: nil, avatarImage: nil),
                                     text: "I can review the findings.")
        let recipients = try #require(TaskChatRouting.addressedRecipients(in: "Please do.", members: roster,
                                                                          replyingTo: quoted.agentAuthorID))
        #expect(recipients == [analyst])

        let plan = TaskChatRouting.followUps(in: "@reviewer: Check the findings", from: analyst, members: roster,
                                             queuedUserReplies: [],
                                             scheduledReplies: Dictionary(uniqueKeysWithValues: recipients.map { ($0, 1) }))
        #expect(plan.enqueue == [reviewer])
        #expect(plan.limited.isEmpty)
        #expect(!TaskChatRouting.canStartReply(to: reviewer, allowsParallelReply: false, activeMembers: [reviewer],
                                              waitingMembers: [], earlierReplyIsWaiting: false))
        #expect(TaskChatRouting.canStartReply(to: reviewer, allowsParallelReply: false, activeMembers: [],
                                             waitingMembers: [], earlierReplyIsWaiting: false))
    }

    @Test func replyQuotePrefersTheChosenMessageOverTheRound() {
        let original = TaskChatMessage(author: .user, text: "Review this")
        let earlier = TaskChatMessage(author: .bot(id: lead, name: "Lead", avatarColor: nil, avatarImage: nil),
                                      text: "The parser drops empty batches")
        let reply = TaskChatMessage(author: .bot(id: lead, name: "Lead", avatarColor: nil, avatarImage: nil),
                                    text: "Agreed", originalUserMessageID: original.id, replyToMessageID: earlier.id)

        #expect(TaskChatReply.quotedMessage(for: reply, in: [original, earlier, reply])?.id == earlier.id)
    }

    @Test func quotePreviewIsOneLineAndShortened() {
        let long = TaskChatMessage(author: .user, text: "First line\n" + String(repeating: "x", count: 300))
        let preview = TaskChatReply.preview(of: long, limit: 40)
        let images = TaskChatMessage(author: .user, text: "", attachmentNames: ["screen.png"])

        #expect(!preview.contains("\n"))
        #expect(preview.count <= 41)
        #expect(preview.hasSuffix("…"))
        #expect(TaskChatReply.preview(of: images) == "screen.png")
    }

    @Test func quoteBodyKeepsEveryLineForTheReplyCard() {
        let text = "Ang · @deepseek-zdr I don't know who's who?\n\nAlso the link is not clickable."
        let message = TaskChatMessage(author: .user, text: text)

        let quote = TaskChatReply.quotePreview(of: message)
        #expect(quote.text == text)
        #expect(!quote.accessibilityText.contains("\n"))
    }

    @Test func quoteBodyShortensOnlyPastItsLimit() {
        let long = TaskChatMessage(author: .user, text: String(repeating: "y", count: 700))
        let short = TaskChatMessage(author: .user, text: String(repeating: "y", count: 500))
        let body = TaskChatReply.quotePreview(of: long, limit: 40).text

        #expect(body.count == 41)
        #expect(body.hasSuffix("…"))
        #expect(TaskChatReply.quotePreview(of: short).text == short.text)
    }

    @Test func quoteBodyFallsBackToAttachmentsAndHidesDraftSource() {
        let files = TaskChatMessage(author: .user, text: "", attachmentNames: ["log.txt", "notes.pdf"])
        let mixed = TaskChatMessage(author: .bot(id: lead, name: "Lead", avatarColor: nil, avatarImage: nil),
                                    text: "Here is my reply.\n\n```openui\nroot = EmailDraft(\"a@b.c\", \"Hi\", \"Body\")\n```\n\nA note about the draft.")

        #expect(TaskChatReply.quotePreview(of: files).text == "log.txt, notes.pdf")
        #expect(TaskChatReply.quotePreview(of: mixed).text == "Here is my reply.\n\nA note about the draft.")
    }

    @Test func imageOnlyQuotesSummarizeImagesWithoutCachedThumbnails() {
        let single = TaskChatMessage(author: .user, text: "  \n", attachmentNames: ["screenshot.PNG"])
        let multiple = TaskChatMessage(author: .user, text: "", attachmentNames: ["a.png", "b.jpeg"])
        let mixed = TaskChatMessage(author: .user, text: "", attachmentNames: ["a.png", "log.txt"])

        let quote = TaskChatReply.quotePreview(of: single)
        #expect(quote.imageCount == 1)
        #expect(quote.thumbnail == nil)
        #expect(quote.text == "1 image")
        #expect(quote.accessibilityText == "1 image")
        #expect(TaskChatReply.quotePreview(of: multiple).text == "2 images")
        #expect(TaskChatReply.quotePreview(of: mixed).text == "1 image, log.txt")
    }

    @Test func captionedQuotesUseTheFirstCachedImageAndAnnounceTheTotal() {
        let thumbnail = Data([1, 2, 3])
        let message = TaskChatMessage(author: .user, text: "Compare these\ntwo screenshots.",
                                      attachmentNames: ["log.txt", "before.heic", "after", "detail.gif"],
                                      attachmentPreviews: [nil, nil, thumbnail])

        let quote = TaskChatReply.quotePreview(of: message)
        #expect(quote.text == message.text)
        #expect(quote.imageCount == 3)
        #expect(quote.thumbnail == thumbnail)
        #expect(quote.accessibilityText == "3 images, Compare these two screenshots.")
    }

    @Test func promptNamesTheMessageTheUserRepliedTo() {
        let earlier = TaskChatMessage(author: .bot(id: lead, name: "Lead", avatarColor: nil, avatarImage: nil),
                                      text: "Build failed at step 4")
        let reply = TaskChatMessage(author: .user, text: "Why step 4?", replyToMessageID: earlier.id)
        let context = TaskChatReply.promptContext(for: reply, in: [earlier, reply])
        let plain = TaskChatReply.promptContext(for: TaskChatMessage(author: .user, text: "Unrelated"),
                                               in: [earlier])

        #expect(context.contains("Build failed at step 4"))
        #expect(context.contains("Lead"))
        #expect(!context.contains("Why step 4?"))
        #expect(plain.isEmpty)
    }

    @Test func savesRepliesInRunStartOrderEvenWhenRunsFinishOutOfOrder() throws {
        let firstPrompt = TaskChatMessage(author: .user, text: "First prompt", transcriptOrder: 1)
        let firstReply = TaskChatMessage(author: .bot(id: lead, name: "Lead", avatarColor: nil, avatarImage: nil),
                                         text: "First reply", transcriptOrder: 2)
        let followUp = TaskChatMessage(author: .user, text: "Follow-up", attachmentNames: ["Image.png"],
                                       transcriptOrder: 3)
        let secondReply = TaskChatMessage(author: .bot(id: reviewer, name: "Reviewer", avatarColor: nil, avatarImage: nil),
                                          text: "Second reply", transcriptOrder: 4)
        var messages = [TaskChatMessage(author: .user, text: "Older prompt"),
                        TaskChatMessage(author: .notice, text: "Older notice"), firstPrompt, followUp]
        let olderMessages = Array(messages.prefix(2))
        messages.insertInTranscript(secondReply)
        messages.insertInTranscript(firstReply)

        let expected = olderMessages + [firstPrompt, firstReply, followUp, secondReply]
        #expect(messages == expected)
        let stored = try JSONEncoder().encode(messages)
        #expect(try JSONDecoder().decode([TaskChatMessage].self, from: stored) == expected)
    }

    @Test func partialRepliesStayWithTheirFailureAndCanBeQuotedAfterReload() throws {
        let prompt = TaskChatMessage(author: .user, text: "Test the app", transcriptOrder: 1)
        let author = TaskChatMessage.Author.bot(id: lead, name: "Lead", avatarColor: nil, avatarImage: nil)
        let first = TaskChatMessage(author: author, text: "Opened the app",
                                    originalUserMessageID: prompt.id, transcriptOrder: 2, isPartialReply: true)
        let second = TaskChatMessage(author: author, text: "Checked the main window",
                                     originalUserMessageID: prompt.id, transcriptOrder: 2, isPartialReply: true)
        let failure = TaskChatMessage(author: .notice, text: "Lead couldn’t finish.", transcriptOrder: 2)
        let later = TaskChatMessage(author: .user, text: "Another request", transcriptOrder: 3)
        var transcript = [prompt, later]
        for message in [first, second, failure] { transcript.insertInTranscript(message) }

        let saved = try JSONEncoder().encode(transcript)
        let restored = try JSONDecoder().decode([TaskChatMessage].self, from: saved)
        #expect(restored == [prompt, first, second, failure, later])
        let followUp = TaskChatMessage(author: .user, text: "Continue from here", replyToMessageID: second.id)
        let context = TaskChatReply.promptContext(for: followUp, in: restored)
        #expect(TaskChatReply.quotedMessage(for: followUp, in: restored)?.agentAuthorID == lead)
        #expect(context.contains("partial reply"))
        #expect(context.contains("Checked the main window"))
    }

    @Test func waitsForSharedComputersAndAmbiguousDefaultBoxes() {
        let production = URL(string: "https://example.test")!
        let staging = URL(string: "https://staging.example.test")!
        let defaultBox = TaskComputerID.box(endpoint: production, name: nil)
        let firstBox = TaskComputerID.box(endpoint: production, name: "first")
        #expect(!TaskComputerID.thisMac.conflicts(with: .thisMac))
        #expect(TaskComputerID.thisMac.sharesDesktop(with: .thisMac))
        #expect(!TaskComputerID.thisMac.sharesDesktop(with: .sandbox))
        #expect(!TaskComputerID.sandbox.conflicts(with: .sandbox))
        #expect(TaskComputerID.sandbox.sharesDesktop(with: .sandbox))
        #expect(!TaskComputerID.thisMac.conflicts(with: .sandbox))
        #expect(defaultBox.conflicts(with: firstBox))
        #expect(firstBox.conflicts(with: defaultBox))
        #expect(!firstBox.conflicts(with: .box(endpoint: production, name: "second")))
        #expect(!defaultBox.conflicts(with: .box(endpoint: staging, name: nil)))
        let sai = TaskComputerID.sai(endpoint: production, machine: "first")
        #expect(sai.conflicts(with: .sai(endpoint: production, machine: "first")))
        #expect(!sai.conflicts(with: .sai(endpoint: production, machine: "second")))
        #expect(!sai.conflicts(with: .sai(endpoint: staging, machine: "first")))
    }

    @Test func enterSendsAResolvedMentionEvenWhenOtherMembersMatch() {
        let members = TaskChatRouting.members(for: [(lead, "Team Lead"), (reviewer, "Lead")])
        let recipients = TaskChatRouting.addressedRecipients(in: "Please review this, @lead", members: members)
        #expect(recipients == [reviewer])
        #expect(TaskChatRouting.composerAction(highlightedMember: nil, suggestedMember: lead,
                                               hasUnfinishedMention: false, canSend: recipients != nil) == .send)
    }

    @Test func enterCompletesAnUnfinishedMentionWithTheVisibleSuggestion() {
        #expect(TaskChatRouting.composerAction(highlightedMember: nil, suggestedMember: lead,
                                               hasUnfinishedMention: true, canSend: false) == .completeMention(lead))
        #expect(TaskChatRouting.composerAction(highlightedMember: nil, suggestedMember: lead,
                                               hasUnfinishedMention: true, canSend: true) == .completeMention(lead))
        #expect(TaskChatRouting.composerAction(highlightedMember: analyst, suggestedMember: lead,
                                               hasUnfinishedMention: true, canSend: false) == .completeMention(analyst))
        #expect(TaskChatRouting.composerAction(highlightedMember: nil, suggestedMember: nil,
                                               hasUnfinishedMention: true, canSend: false) == .none)
    }

    @Test func parallelRepliesCanPassOtherMembersWithoutPassingTheirOwnQueue() {
        #expect(TaskChatRouting.canStartReply(to: analyst, allowsParallelReply: true, activeMembers: [lead],
                                              waitingMembers: [reviewer], earlierReplyIsWaiting: true))
        #expect(!TaskChatRouting.canStartReply(to: lead, allowsParallelReply: true, activeMembers: [lead],
                                               waitingMembers: [], earlierReplyIsWaiting: false))
        #expect(!TaskChatRouting.canStartReply(to: analyst, allowsParallelReply: true, activeMembers: [],
                                               waitingMembers: [analyst], earlierReplyIsWaiting: true))
        #expect(!TaskChatRouting.canStartReply(to: analyst, allowsParallelReply: false, activeMembers: [lead],
                                               waitingMembers: [], earlierReplyIsWaiting: false))
        #expect(!TaskChatRouting.canStartReply(to: analyst, allowsParallelReply: false, activeMembers: [],
                                               waitingMembers: [reviewer], earlierReplyIsWaiting: true))
        #expect(TaskChatRouting.canStartReply(to: analyst, allowsParallelReply: false, activeMembers: [],
                                              waitingMembers: [], earlierReplyIsWaiting: false))
    }

    @Test func aPickedResponderCanStartWhileAnotherMemberWorks() throws {
        let context = TaskChatResponder.Context(text: "Find the newest data.", history: [], candidates: [
            .init(id: lead, name: "Lead", handle: "lead", capabilities: ["research"], isAvailable: false),
            .init(id: analyst, name: "Data Analyst", handle: "data-analyst", capabilities: ["research"], isAvailable: true),
        ], previousResponderID: lead, hasAttachments: false)
        let picked = try #require(TaskChatResponder.fallback(for: context))
        #expect(picked == analyst)
        #expect(TaskChatRouting.canStartReply(to: picked, allowsParallelReply: true, activeMembers: [lead],
                                              waitingMembers: [lead], earlierReplyIsWaiting: true))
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
        #expect(TaskChatRouting.addressedRecipients(in: "@lead check this", members: edited, reservedHandles: reserved) == [])
        #expect(TaskChatRouting.userRecipients(in: "@analyst check this", members: edited, reservedHandles: reserved) == [analyst])
        #expect(TaskChatRouting.userRecipients(in: "@lead-2 check this", members: edited, reservedHandles: reserved) == [reviewer])
    }

    @Test func resolvesMultipleUserMentionsByHandleAndFullName() {
        let prompt = "Ask @REVIEWER and @Data Analyst to work together. @reviewer, please handle review."
        #expect(TaskChatRouting.userRecipients(in: prompt, members: roster) == [reviewer, analyst])
        #expect(TaskChatRouting.userRecipients(in: "Send (@data-analyst) the figures.", members: roster) == [analyst])
        #expect(TaskChatRouting.userRecipients(in: "@lead,@reviewer", members: roster) == [lead, reviewer])
    }

    @Test func addressesOnlyResolvedMentions() {
        #expect(TaskChatRouting.addressedRecipients(in: "Check `@lead` and test@example.test.", members: roster) == [])
        #expect(TaskChatRouting.addressedRecipients(in: "Ask @unknown.", members: roster) == [])
        #expect(TaskChatRouting.addressedRecipients(in: "@reviewer and @Data Analyst and @reviewer", members: roster)
                == [reviewer, analyst])
        let mixed = "@reviewer and @unknown"
        #expect(TaskChatRouting.addressedRecipients(in: mixed, members: roster) == [reviewer])
        #expect(TaskChatRouting.mentionRanges(in: mixed, members: roster).map { String(mixed[$0]) } == ["@reviewer"])
    }

    @Test func leavesUnknownAndAmbiguousMentionsAsProse() {
        #expect(TaskChatRouting.userRecipients(in: "Ask @unknown.", members: roster) == [lead, analyst, reviewer])
        #expect(TaskChatRouting.userRecipients(in: "Ask @lead and @unknown.", members: roster) == [lead])
        #expect(TaskChatRouting.addressedRecipients(in: "Ask @leader.", members: roster) == [])
        #expect(TaskChatRouting.addressedRecipients(in: "Ask @lead-other.", members: roster) == [])
        let duplicates = TaskChatRouting.members(for: [(lead, "Review Team"), (reviewer, "Review Team")])
        #expect(TaskChatRouting.addressedRecipients(in: "Ask @Review Team.", members: duplicates) == [])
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

    @Test(arguments: ["continue", "Continue.", "  Keep going! ", "Go on…", "Please continue.",
                      "Continue, please.", "Please, go on.", "keep   going"])
    func recognizesBareContinuationRequests(_ text: String) {
        #expect(TaskChatRouting.isContinuationRequest(text))
    }

    @Test(arguments: ["", "continue reviewing the PR", "@lead continue", "continue if approved",
                      "Can you continue the review?", "continue\nnext task", "`continue`", "> continue"])
    func keepsSpecificPromptsAndLiteralsOutOfContinuationRouting(_ text: String) {
        #expect(!TaskChatRouting.isContinuationRequest(text))
    }

    @Test func extractsOnlyTheMatchingBotsStandaloneRequests() throws {
        let target = try #require(roster.first(where: { $0.id == lead }))
        let reply = """
        Check the examples before working with @lead.
        `@lead: Inline code.`
        > @lead: A quoted example.
        ~~~
        @lead: Fenced code.
        ~~~
            @lead: Indented code.
        @leader: A different handle.
        @lead-2: A similar handle.
        @data-analyst: Ask a different agent.
        @LEAD:   Review the figures: include the exceptions.
        @lead:
        @lead: Verify `report.csv`.
        """
        #expect(TaskChatRouting.botRequest(in: reply, to: target) == "Review the figures: include the exceptions.\nVerify `report.csv`.")
        #expect(TaskChatRouting.botRequest(in: "@leader: Follow up.\n> @lead: Example.", to: target) == nil)
        #expect(TaskChatRouting.botRecipients(in: reply, members: roster) == [analyst, lead])
    }

    @Test func handoffsCanQueueWithoutRequiringAReply() throws {
        let target = try #require(roster.first(where: { $0.id == lead }))
        let queued = "@lead: [queue] Check the report."
        let mixed = queued + "\n@reviewer: Check the sources.\n@lead: Send me your findings."
        let queuedHandoff = try #require(TaskChatRouting.botHandoff(in: queued, to: target))
        let mixedHandoff = try #require(TaskChatRouting.botHandoff(in: mixed, to: target))

        #expect(queuedHandoff.text == "Check the report.")
        #expect(!queuedHandoff.needsReply)
        #expect(TaskChatRouting.botRecipients(in: queued, members: roster) == [lead])
        #expect(mixedHandoff.text == "Check the report.\nSend me your findings.")
        #expect(mixedHandoff.needsReply)
        #expect(TaskChatRouting.botRecipients(in: "@lead: [queue]", members: roster).isEmpty)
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

    @Test func keepsSenderIdentityAndTimestampsWhenMessagesAreSaved() throws {
        let sentAt = Date(timeIntervalSince1970: 1_700_000_000)
        let messages = [
            TaskChatMessage(author: .user, text: "Please compare the reports.", sentAt: sentAt),
            TaskChatMessage(author: .bot(id: analyst, name: "Data Analyst", avatarColor: 1, avatarImage: "avatar.png"),
                            text: "The totals agree.", sentAt: sentAt.addingTimeInterval(60)),
            TaskChatMessage(author: .bot(id: lead, name: "Lead", avatarColor: nil, avatarImage: nil, harness: .codex),
                            text: "The reports are ready.", sentAt: sentAt.addingTimeInterval(90)),
            TaskChatMessage(author: .notice, text: "The task paused."),
        ]
        let saved = try JSONEncoder().encode(messages)
        #expect(try JSONDecoder().decode([TaskChatMessage].self, from: saved) == messages)
    }

    @Test func keepsAttachmentPreviewsInOrderAndReadsOlderMessages() throws {
        let older = TaskChatMessage(author: .user, text: "", attachmentNames: ["old.png"])
        let message = TaskChatMessage(author: .user, text: "", attachmentNames: ["missing.png", "photo.png"],
                                      attachmentPreviews: [nil, Data([1, 2, 3])])
        let saved = try JSONEncoder().encode([older, message])
        let restored = try JSONDecoder().decode([TaskChatMessage].self, from: saved)
        #expect(restored == [older, message])
    }

    @Test func groupsSharedComputersWithoutMixingServersOrTargets() throws {
        let production = try #require(URL(string: "https://api.example.test"))
        let staging = try #require(URL(string: "https://staging.example.test"))
        let sandbox = TaskComputerID(location: .linuxVM, computer: nil, endpoint: nil, machine: nil, box: nil)
        let mac = TaskComputerID(location: .thisMac, computer: nil, endpoint: nil, machine: nil, box: nil)
        let first = TaskComputerID(location: .cloud, computer: .sai, endpoint: production, machine: "same-id", box: nil)
        let second = TaskComputerID(location: .cloud, computer: .sai, endpoint: staging, machine: "same-id", box: nil)
        let third = TaskComputerID(location: .cloud, computer: .sai, endpoint: production, machine: "other-id", box: nil)
        let defaultBox = TaskComputerID(location: .cloud, computer: .box, endpoint: staging, machine: nil, box: nil)
        let blankBox = TaskComputerID(location: .cloud, computer: .box, endpoint: staging, machine: nil, box: "  ")
        #expect(sandbox == .sandbox)
        #expect(mac == .thisMac)
        #expect(first != second)
        #expect(first != third)
        #expect(defaultBox == blankBox)
        #expect(defaultBox != second)
    }
}

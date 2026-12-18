# Group chat state

A group chat is a room of members, a transcript, and a queue of requests. A reply is a fresh
`AgentSession` each time, so anything that has to outlive one reply belongs to the room, not the
session.

## 2026-12-17 — the deletion test checked for idle before reply cleanup finished

**Symptom.** The active-reply deletion test intermittently found work still active after the session stopped.

**Cause.** `TaskChatsTests.deletingRoomStopsActiveReplyWithoutRestoringHistory` waited for the session
to stop. `TaskChats.hasActiveRuns` also tracks pending completion work.

**Cost.** The test failed in macOS CI before checking the final persisted state.

**Rule.** Wait for the stopped session's completion task before checking that a deleted room stays deleted.

**Check.** `swift test` verifies that the room is absent both in memory and when reloaded from disk
after completion settles.

## 2026-12-15 — review routing blocked a named agent

**Symptom.** A person could not send a review request to an agent that had worked on the pull request.

**Cause.** The send path applied the contributor filter for independent reviews to recipients the
person had already selected.

**Rule.** Honor resolved mentions and explicit reply recipients even when the agent contributed.
Use contributor history when Agent S chooses an independent reviewer.

**Check.** `TaskChatsTests.aReviewHonorsExplicitRecipientsAndOtherwiseChoosesAnotherMember` sends
the same quoted review request with a mention, a selected reply recipient, and automatic routing.

## 2026-12-09 — a group member began with no memory of the agent it came from

**Symptom.** An agent that had kept notes for months joined a new group chat as a member that knew
nothing: no preferences, no decisions, no active work.

**Cause.** `GroupMember.From` mints a new `Conversation`, memory is one file per agent id, and the
member's id is new, so the member read an empty file.

**Cost.** The person re-explained the context, or copied notes by hand in the context panel.

**Rule.** When a conversation is created on behalf of an existing agent, offer that agent's notes with
a choice per agent. Copy notes only (`AgentMemoryStore.CarryNotesFrom`), never the sessions keyed by
route: a session resumes the source agent's own chat. Copy after the room is saved, so a cancelled
dialog leaves no files behind.

## 2026-12-08 — terminal steps all looked alike

**Symptom.** The activity list repeated “Run a terminal command” across several rows.

**Cause.** `ToolActivity.commandActivityTitle` had labels for individual development commands.
A recognized action lost its label when the agent combined it with another action or filtered its output.

**Cost.** A person had to expand the rows to tell a Git check from a test run.

**Rule.** Describe recognized command sequences from the input already available when the step starts.
Use fixed action labels for compound commands. Keep paths, search terms, other arguments, and output
in the expanded details. Use a generic label when the sequence cannot be described reliably.

**Check.** Run `swift test --filter 'ToolActivityTests|TaskChatLiveStatusTests'` from `app/macos`.

## 2026-12-07 — a per-conversation fix that group chat could never use

See [attachments](macos-attachments.md#2026-12-07--a-per-conversation-fix-that-group-chat-could-never-use).
The same trap applies to anything else added to `AgentSession` as conversation state.

## 2026-12-07 — the transcript sorted on keys most messages did not have

**Symptom.** Long group chats sometimes drew a blank transcript with the composer still working.

**Cause.** `TaskChatMessage.transcriptOrder` is optional and older messages were saved without one,
so `orderInTranscript` returned `0` for 346 of 482 messages in the main room. The view sorts by that
value and Swift's sort is not stable, so the visible order was undefined. Separately, the bottom
scroll anchor resolves against estimated row heights in a `LazyVStack`; when the estimate overshoots,
the clip view sits past the end of the document and nothing repopulates the viewport.

**Cost.** Reported as "when i type message sometimes, it becomes blank" — intermittent, so it read
as a typing bug rather than an ordering and scrolling bug.

**Rule.** Two rules. (1) Assign a position once, from the stored order, when a transcript without
positions is loaded; do not sort on equal keys. (2) Clamp the clip view inside the document after a
layout change, and never while the user is live-scrolling, so the rubber band still works.

**Check.** `TaskChatTests.storedOrderBecomesAnExplicitOrderWithoutLosingAnything`,
`TaskChatsTests.messagesSavedWithoutAnOrderAreNumberedInStoredOrderOnLoad`, and
`TaskChatTranscriptScrollTests.anOffsetPastTheEndIsPulledBackIntoTheTranscript`.

## 2026-12-07 — the recorder learned routing preferences from questions about routing

**Symptom.** Two stored assignment lessons, both learned from messages asking *how routing works*:
"but there are some rules like if something happens, call someone" → one member, "or if something
happens, call an agent that looks like something" → another.

**Cause.** `assignmentExample` accepted any standalone user message with two content terms, and the
picker's own prompt lets the model append `learn` when it thinks the choice is durable. A question
about the group's design passes both.

**Cost.** The picker would route a similar question to whichever member happened to answer the
meta-question, for the wrong reason.

**Rule.** Learn only from a message that asks for work: it must contain a work verb, and it must not
be dominated by vocabulary about the group's own configuration (assignment, memory, routing, rules,
prompts, members) unless it also names a concrete artifact (file, repo, PR, test, error, path).

**Check.** `TaskChatResponderTests.learnsNothingFromAQuestionAboutHowTheGroupItselfWorks` and
`stillLearnsFromWorkRequests`.

## 2026-12-07 — the classifier copied its own prompt example

**Symptom.** 67 of 96 task records were titled "Fix local VM clipboard", and none of the 67 source
messages mentioned the clipboard.

**Cause.** The classifier prompt contained a literal example
`{"action":"new","title":"Fix local VM clipboard"}`; the on-device model echoed it as its answer,
`result(from:)` trusted `response.title`, and `record` inserted one task per request with no dedupe.

**Cost.** The task list became unusable and kept growing, because nothing was ever closed either.

**Rule.** Never put a concrete example in a structured-output prompt unless the parser rejects it as
an answer, and derive titles from the user's own request.

**Check.** `GroupChatTasksTests.repeatedModelTitleDoesNotPolluteChatTaskHistory`.

## 2026-12-07 — staged paths outlived the route that wrote them

**Symptom.** None yet — found in review. A member removed and re-added through the group editor
recovered its previous staged paths, and two different cloud computers were both labelled
"not this Mac".

**Cause.** The group editor filtered `saiSessions` against `oldRoutes` but left `stagedAttachments`
alone, and the stored entry had only `isLocal: Bool` — enough to say "not this Mac", not enough to
say *which* computer.

**Rule.** Give every staged entry a destination identity (`AgentConfig.attachmentDestination`) and
reuse it only on that destination. Drop staged entries in the group editor when the route changes or
the member is removed, the same way `saiSessions` is dropped.

**Check.** `TaskChatsTests.aStagedCopyIsReusedOnlyOnTheComputerThatMadeIt` and
`AgentSessionAttachmentPathTests.twoCloudComputersAreDifferentDestinations`.

## 2026-12-07 — the first scroll gesture was clamped before it was tracked

**Symptom.** None yet — found in review. The clamp could fight the user's first scroll movement.

**Cause.** `TranscriptScrollObserver.ObserverView.isLiveScrolling` was first set in
`didLiveScroll`, which can arrive *after* the first bounds change of a gesture. That first change
saw the guard unset and was clamped.

**Rule.** Track the gesture from `willStartLiveScrollNotification`, and coalesce the correction to
the next runloop pass so it never writes an offset while SwiftUI is applying layout.

**Check.** `TaskChatTranscriptScrollTests.aGestureIsTrackedFromItsStartNotification` and
`onlyAnOffsetPastTheEndIsCorrected`.

## 2026-12-07 — the automatic-learning filter also blocked explicit corrections

**Symptom.** None yet — found in review. The user could no longer use **Remember Assignment** on a
message without a listed work verb, such as "Summarize the quarterly results".

**Cause.** The work-verb gate was added inside `assignmentExample`, which also gates the UI
candidates and the manual `AssignmentLesson` initializer — not just automatic learning.

**Rule.** Apply automatic eligibility only in `learnAssignment`. An explicit correction is the user's
own choice and is never filtered.

**Check.** `TaskChatResponderTests.anExplicitCorrectionIsAllowedForAMessageThatIsNotAutomaticWork`
and `aQuestionAboutTheGroupIsNotLearnedEvenWhenItNamesAWorkVerb`.

## 2026-12-08 — the newest attachment was handed to a follow-up about an older one

**Symptom.** None yet — found in review. A follow-up about one attachment could receive a later,
different one, and a member that already had the first file was never given the second.

**Cause.** `TaskChatRoom.sourceAttachments` was a single value holding the most recent attachment
message, and `advance` only resolved a source when the member had no cached paths. So the room
answered "which files?" with "the newest" instead of "the ones this request is about", and a member
with one copy skipped resolution entirely.

**Rule.** Key sources by the message that carried them (`sourceAttachments: [UUID:
TaskChatSourceAttachments]`) and resolve the reply's own message: a handoff keeps the round's root, a
continuation names the original, a quoted reply points at what it answers, and a message that
directly follows the attachment message is about it. A standalone message about something else
resolves to nothing. Resolve per request, never from a cache.

**Check.** `TaskChatsTests.aFollowUpAboutAnEarlierAttachmentGetsThatAttachment` covers A → B →
follow-up on A, and an unrelated text-only message receiving nothing.

## 2026-12-08 — two members on one computer staged the same batch twice

**Symptom.** None yet — found in review. Two members on the same local VM each copied the room's
batch into their own Mac folder and then each created a separate guest folder for the same files.

**Cause.** `TaskChatStagedAttachments` was keyed by member, so the room could not see that the
computer already had a copy. Staging was also recorded in `complete`, at the end of the turn, so an
overlapping reply could not see it at all.

**Rule.** Key a staged copy by source batch and destination (`TaskChats.stagingKey`), not by member,
and record it as soon as staging succeeds (`AgentSession.onStagedAttachments`) so a reply already in
flight reuses it. Assert the number of staging operations, not just that the second member got paths.

**Check.** `TaskChatsTests.twoMembersOnTheSameComputerStageTheFilesOnce` launches both replies in one
`advance` pass and expects exactly one staging operation.

## 2026-12-08 — the cloud Sai follow-up had no attachment path at all

**Symptom.** None yet — found in review. A group member running on cloud Sai received the room's
files on the attachment turn and nothing on a follow-up.

**Cause.** `TaskChats.canRestage` allowed only `usesLocalComputer` and `privacy == .thisMac`, while
the original upload path allows `harness == .sai` too (`AppModel.canAttachFiles`). The two checks had
drifted apart, so a supported route was silently excluded.

**Rule.** Derive the follow-up check from the same predicate that let the files in
(`canRestage` calls `AppModel.canAttachFiles`), and decide the per-route behaviour explicitly. Cloud
Sai keeps nothing between runs, so every turn uploads the room's copy again rather than recording a
staged path it cannot name.

**Check.** `TaskChatsTests.aSaiFollowUpGetsTheRoomsFiles` expects two uploads — the attachment turn
and the follow-up.

## 2026-12-08 — the newest upload won a race against the quoted lineage

**Symptom.** A reply that quoted an older message about one set of files was handed a newer upload
instead, and every handoff on that round got the same wrong files.

**Cause.** `TaskChats.sourceMessageID` put four starting points in one first-in-first-out queue: the
message itself, the round's original, the quoted parent, and the upload immediately before the
message. `.followUp` parents were appended to the *back* of that queue, so the implicit
previous-upload candidate was dequeued before the quoted message's own lineage was expanded. Ordering
by insertion, rather than by how explicit the link is, is what inverted it.

**Cost.** Two review rounds; the first fix added the persisted source and still resolved in the wrong
order.

**Rule.** Expand stated lineage — the message, the round's original, the quoted parent, and the
transitive `.followUp` chain — completely before considering anything implicit. Resolve once, when the
user sends, and store the answer on the message (`TaskChatMessage.attachmentSourceMessageID`), because
a reply that starts later resolves against a room that has moved on.

**Check.** `TaskChatsTests.aQuotedReplyAboutAnOlderUploadGetsThatUploadNotTheNewestOne` attaches A,
replies about A, uploads B, then quotes the reply and expects A.

## 2026-12-08 — a source was forgotten while messages still pointed at it

**Symptom.** With 13 uploads in a room, a reply that was still waiting lost its files, and quoting an
older message no longer resolved to the copy that was still on disk.

**Cause.** `TaskChats.send` pruned `sourceAttachments` to the newest 12 whenever a 13th arrived. Age is
not a reason to forget: a queued reply can name an old upload, and any message still on screen can be
quoted.

**Rule.** Keep a source while a message in the room still points at it. What bounds the data is the
guest sweep, which only removes batches no chat references — not a count in the room.

**Check.** `TaskChatsTests.anUploadStaysResolvableAfterManyNewerOnes` sends 13 uploads and expects the
first one to still resolve.

## 2026-12-09 — non-agent mentions blocked sending

**Symptom.** A group message containing an unknown @handle could neither send nor appear in the
transcript, even when it also named an agent in the room.

**Cause.** `TaskChatRouting.addressedRecipients` returned nil for unresolved handles, which both
the macOS composer and `TaskChats.send` treated as a validation failure.

**Rule.** Keep unresolved handles in the message and route to the resolved members. Use the normal
responder selection when the message addresses nobody. Keep Send available while a suggestion is
visible so the person can submit the draft as typed.

**Check.** `TaskChatsTests.nonAgentMentionsSendAndPreserveTheirText` checks the transcript and
dispatch for an unknown handle alone and alongside an agent mention.

## 2026-12-12 — DeepSeek clones were unavailable in the sandbox

**Symptom.** Mentioning a busy DeepSeek Harness member in a macOS group chat offered waiting or
steering, with no option to run a clone on that member's sandbox.

**Cause.** `TaskChats.busyOffers` and the queue required This Mac for cloning. The sandbox turn
registry and DeepSeek's guest model configuration also used the member's credential owner as their
key, which would have made simultaneous runs share one reservation and generated configuration.

**Cost.** A second request could not run alongside the member's current reply.

**Rule.** Make cloning available for sandbox DeepSeek in the same room after an explicit choice.
Give the clone its own sandbox reservation, tunnel and guest model configuration while keeping
the member's model credentials.

**Check.** `TaskChatsTests.busySandboxMemberStartsAnExplicitCloneInParallel` sends a second
request to a busy member, selects Clone through the busy card's handler and checks the parallel
reply and the conflict in another room. For the native check, send a long-running request to a
sandbox DeepSeek member, mention it again while the first reply runs, choose **Run a clone**, and
verify that both replies stay active and stopping either leaves the other running.

## 2026-12-12 — Claude Code was missing from sandbox cloning

**Symptom.** A busy sandbox Claude Code member offered **Wait** in group chat but did not offer
**Run a clone**.

**Cause.** The sandbox clone capability covered DeepSeek only. Enabling Claude Code also exposed
the per-member background browser to concurrent replies.

**Cost.** Claude Code could only answer one request at a time, and parallel replies would have
shared the same background tabs and browser references.

**Rule.** Allow explicit same-room Claude Code clones with separate guest turns and model tunnels.
Give sandbox clones a temporary background browser within their own service. Keep visible browser
and desktop actions on the existing shared desktop lease.

**Check.** `TaskChatsTests.busySandboxMemberStartsAnExplicitCloneInParallel` covers Claude Code and
DeepSeek. `SandboxCodexTurnTests.claudeCloneHasItsOwnServiceDesktopLeaseAndTemporaryBrowser` checks
the guest launch and stop commands. In Agent S Dev, mention a busy sandbox Claude Code member,
choose **Run a clone**, and verify that each reply can finish independently.

## 2026-12-12 — Auto approve gave the wrong impression about filesystem access

**Symptom.** With Auto approve enabled in a group, a Codex clone still asked to read a file outside its workspace.

**Cause.** `TaskChatView.headerActions` described when approvals apply without explaining that a Codex sandbox permission request requires its own decision. `ApprovalCard` listed the requested paths without explaining the sandbox boundary.

**Cost.** The confirmation looked like a failure to apply the group setting to the clone.

**Rule.** Explain filesystem permissions in the approvals menu for groups with a sandboxed This Mac Codex member. Explain the extra access on the shared filesystem approval card.

**Check.** Open the approvals menu in a group with a sandboxed This Mac Codex member. Enable Auto approve and ask a clone to read a synthetic file outside its workspace. Verify the menu and card explain the request and the clone waits for a decision.

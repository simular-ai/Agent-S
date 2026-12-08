# Group chat state

A group chat is a room of members, a transcript, and a queue of requests. A reply is a fresh
`AgentSession` each time, so anything that has to outlive one reply belongs to the room, not the
session.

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

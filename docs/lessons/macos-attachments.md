# Attachments and staging

Files the user attaches are copied into the app's data folder, then — for an agent that runs on a
computer — staged on that computer and named in the turn's prompt. Almost every mistake here came
from a fix that was true for one route, one turn or one room type and was described as if it were
true for all of them.

## 2026-12-07 — a follow-up lost the file it was given

**Symptom.** "If I drag a file to attachment and ask it to do something in the local vm, it doesn't
have the file in the vm."

**Cause.** Two independent faults. `copyToSandbox` staged into
`/home/<user>/.agent-s-attachments-<uuid>/<index>/<name>` — dot-prefixed, outside `~/work` where
every harness runs, and outside `/mnt/sai` that the Files panel shows — so the agent only found the
file if it quoted the path out of its prompt verbatim. And `turnAttachments` is cleared at the end
of the turn, so a follow-up turn got a prompt with no path at all while the file still sat on the
guest.

**Cost.** The user reported the same bug twice: once as "no file in the vm", once as "anything else
not fixed?", because the first fix only covered the attachment turn.

**Rule.** Stage inside the harness working directory (`~/work/agent-s-attachments/<uuid>/<index>`),
and keep the staged paths for the whole conversation, not one turn.

**Check.** `SandboxAttachmentPathTests` pins the directory, the follow-up prompt wording and the
path accumulation. On a live guest, `ls ~/work/agent-s-attachments` after an attachment turn.

## 2026-12-07 — a per-conversation fix that group chat could never use

**Symptom.** The follow-up fix above worked in a one-to-one chat and not in group chat.

**Cause.** Retention lived in `private var stagedGuestAttachmentPaths` on `AgentSession`, but group
chat builds a **new** `AgentSession` for every reply (`TaskChats.swift`, where `TaskChatSession` is
created per queued request) and drops it on completion. So the list was empty again on the very next
message.

**Cost.** The original bug appeared fixed in the only place it was tested, and stayed broken where
the user actually hit it.

**Rule.** When state is added to `AgentSession` for "this conversation", check who owns the
conversation. In group chat the room owns it (`TaskChatRoom.stagedAttachments`); in a one-to-one chat
the session does (`SavedAgent.stagedAttachmentPaths`). Both have to be wired.

**Check.** `TaskChatsTests.aSavedChatRemembersWhereItsFilesWereStaged` and
`messagesSavedWithoutAnOrderAreNumberedInStoredOrderOnLoad` cover the persistence side. Search for
every `AgentSession(` construction before assuming one conversation maps to one session.

## 2026-12-07 — the sweep could delete files a live conversation still named

**Symptom.** None yet — found by reading. The sweep removed every staged batch older than seven
days, including a batch a long-running conversation still pointed at.

**Cause.** `copyToSandbox` built its sweep from age alone. It had no knowledge of which batches any
chat referenced, because that information lives on the Mac side.

**Cost.** Would have been silent: the prompt keeps naming a path that no longer exists, and the agent
reports the file as missing.

**Rule.** Never delete a staged batch by age alone when the Mac can say which ones are live. Pass the
live batch ids into the command (`ChatAttachments.sweep(parent:guestUser:keeping:)`) and keep every
one of them, however old. Without a list, apply only the age rule to the legacy hidden folders.

**Check.** `SandboxAttachmentPathTests.theGeneratedSweepRemovesOnlyBatchesNothingPointsAt` runs the
**generated** script against a temporary tree: an old referenced batch and a fresh batch survive, an
old unreferenced one is removed.

## 2026-12-07 — one route was verified, and all of them were described

**Symptom.** A report claimed the in-app harness routes "call `modelPrompt(for:)` with no paths at
all". They do get the Mac file paths on the attachment turn, via `turnAttachments`.

**Cause.** The claim was generalised from the guest path plumbing without reading the `This Mac`
branch of `modelPrompt`, which substitutes `turnAttachments?.files` for the guest paths.

**Cost.** A correction had to be issued in the next message, which undermines the parts of the report
that were right.

**Rule.** Describe a fix route by route. `modelPrompt` has three inputs — guest paths, Mac paths and
earlier paths — and each route uses a different subset; say which one changed.

**Check.** Read the branch you are describing, at the line, before writing the sentence.

## 2026-12-07 — the keep list named folders staging never created

**Symptom.** None yet — found in review of the sweep fix. The sweep was told which batches were live
but would still delete a batch a live conversation named.

**Cause.** `copyToSandbox` invents a fresh UUID for the guest folder, but
`TaskChats.liveAttachmentBatches()` and `AppModel.liveAttachmentBatches()` collected
`attachmentBatchID` from a message. That field is the **Mac upload** folder, a different folder with
a different name. The keep set therefore never matched a guest folder, and the 24-hour rule removed
every one of them. The two collectors also read only their own chat type, and `prefix(60)` dropped
live ids silently.

**Cost.** Would have been silent: the prompt keeps naming a path that no longer exists.

**Rule.** Build the keep set from the folder id staging actually returns, persist it beside the paths
(`TaskChatStagedAttachments.batchIDs`, `SavedAgent.stagedAttachmentBatchIDs`), union both chat types
in one collector, and never truncate the list.

**Check.** `SandboxAttachmentPathTests.theKeepListCarriesEveryLiveBatch` and
`TaskChatsTests.theKeepListUsesTheStagedFolderNotTheUploadId`.

## 2026-12-07 — the follow-up fix skipped the route the user was on

**Symptom.** Follow-up files still went missing for agents that run on This Mac.

**Cause.** Retention was recorded only in the sandbox branch of `AgentSession`, where `copyToSandbox`
runs. The Claude and Codex in-app paths call `modelPrompt(for:)` directly and never entered that
branch, and their call sites passed no `earlierPaths` at all.

**Cost.** The fix was true for the local VM and described as if it were true everywhere.

**Rule.** Record a turn's files where every route passes — inside `modelPrompt`, via
`AgentSession.turnAttachmentPaths` — and pass `earlierPaths` at every call site, not just the guest
one. Earlier paths are only reused on the computer they were staged on.

**Check.** `AgentSessionAttachmentPathTests` covers the attachment turn, the text-only follow-up, and
a route change that must drop the earlier paths.

## 2026-12-07 — a second member was never given the room's files

**Symptom.** A follow-up addressed to a different member of the same room got no path, even when
both members run on the same local VM.

**Cause.** `TaskChatStagedAttachments` is keyed by member, and the follow-up only restored files that
the *selected* member had already staged. A member that had not replied before had nothing to
restore, and `round.attachments` is nil on a text-only follow-up.

**Rule.** Keep the source batch at room scope (`TaskChatRoom.sourceAttachments`) and re-stage it for
a member that has no copy on its destination. A clone finishing later must merge into the latest
room state, not replace it.

**Check.** `TaskChatsTests.aFollowUpAboutAnEarlierAttachmentGetsThatAttachment` and
`twoMembersOnTheSameComputerStageTheFilesOnce`.

## 2026-12-08 — the room's copy was deleted at the end of the turn that used it

**Symptom.** In a group chat, the message that carried the file worked. The *next* message in the
same room — "now run it" — named no file, even though the file was still on the computer.

**Cause.** `AppModel.launchTaskRun` called `ChatAttachments.stageForTurn` for every route, including
This Mac, which copied the room's batch into a fresh per-reply folder under
`chat-attachments/<session.id>/`. `AgentSession.finalizeTurn` then called
`turnAttachments?.discard()` because the run is a task run. `modelPrompt` had already recorded those
per-reply paths as `stagedAttachmentPaths`, so `TaskChats.complete` saved paths into the room that
had just been deleted. The non-empty cache then suppressed recovery from the room's own source.

**Cost.** The whole point of the previous fix — a follow-up keeps access — was false for every
This Mac member, and true only by accident for the local VM, where the *guest* copy was recorded
rather than the Mac one.

**Rule.** A room owns its batch for the room's lifetime. A turn that reads files already on its own
computer must adopt them in place (`ChatAttachments.reusingInPlace()`, `discardable: false`) rather
than copy and delete. Only a copy made for another computer is discarded with the turn, and only
that copy is recorded as staged.

**Check.** `TaskChatsTests.aThisMacFollowUpReadsTheRoomsFilesAfterTurnCleanupAndReload` reads the
file's contents after `discard()`, after a reload, and after a follow-up resolves the source again.

## 2026-12-08 — the identity check compared a file with itself

**Symptom.** None yet — found in review. Reopening a room whose attachment was an oversized file
would accept a *different* file that had since been written at the same path.

**Cause.** `TaskChatSourceAttachments` saved only the path. `ChatAttachments(adopting:files:
localReferences:)` then recorded the identity of whatever file it found, and `stageForTurn` compared
the file against the identity just recorded — always equal. The check existed and could never fail.

**Rule.** Record the identity (`LocalReferenceIdentity`, device and inode) at the moment the user
attaches the file, persist it beside the path, and pass it into the adopting initializer. A
comparison must have one operand that predates the check.

**Check.** `TaskChatsTests.aReplacedOversizedFileIsRefusedOnAFollowUp` replaces the file after
attaching it and expects `reusingInPlace()` to throw.

## 2026-12-08 — an empty keep list skipped the folder it was meant to sweep

**Symptom.** None yet — found in review. Deleting the last room or chat could leave its guest copies
on the disk indefinitely.

**Cause.** `ChatAttachments.sweep(parent:guestUser:keeping:)` took `[UUID]` and treated an empty list
as "no information", returning only the legacy age rule. An empty list is also what an authoritative
inventory looks like when nothing points at anything — the two cases were the same value.

**Rule.** Model "unknown" and "empty" as different values: `keeping: [UUID]?`, where `nil` means the
inventory could not be taken and an empty array means nothing is referenced and everything may go.

**Check.** `SandboxAttachmentPathTests.anEmptyKeepListStillSweepsTheManagedRoot`,
`theGeneratedSweepRemovesAnOldBatchWhenNoChatPointsAtIt` and
`theGeneratedSweepLeavesTheManagedRootAloneWhenTheListIsUnknown` run the generated script in `/bin/sh`.

## 2026-12-08 — a remembered copy was used without asking the computer

**Symptom.** After a guest folder disappeared, every later turn kept naming a file that was not
there, and the room could never stage its own surviving copy again.

**Cause.** `TaskChats` treated a hit in `stagedAttachments` as proof: it restored the paths and set
`attachments = nil`, which is the only thing that makes `AgentSession` stage. The room's metadata
outlives the guest folder, and the guest can lose a batch independently of the room, so the cache was
being trusted as a fact about a computer it had never asked.

**Cost.** A reply that names a missing file, which reads to the user as the agent ignoring the
attachment, and no way to recover without a new upload.

**Rule.** Validate at the destination. A remembered guest path is a claim to check, not a fact: run
`ChatAttachments.guestPathsExist` before reusing it, and keep the room's own batch
(`AgentSession.rememberedAttachmentSource`) so a lost copy can be staged again. When neither exists,
clear the paths and tell the user to attach the files again instead of naming them.

**Check.** `SandboxAttachmentPathTests.theGuestPathCheckOnlyPassesWhenEveryFileIsStillThere` runs the
generated command in `/bin/sh` against a real file and a missing one.
`TaskChatsTests.aRememberedCopyKeepsTheRoomsFilesAvailableForRestaging` asserts the follow-up reuses
the copy and still carries the room's batch as a fallback.

## 2026-12-08 — copies saved by an earlier build were unreachable

**Symptom.** A room upgraded from an earlier build lost access to files that were still on disk.

**Cause.** Resolution went only through `TaskChatRoom.sourceAttachments`, a dictionary added in this
PR. Rooms written before it decode with `nil`, so every reply resolved to nothing even though
`TaskChatMessage.attachmentBatchID`, `attachmentNames` and `savedAttachment(for:at:in:)` could still
locate the copies.

**Rule.** When a lookup moves to a new structure, keep a recovery path for data the old one left
behind, and verify it against the disk rather than assuming. A message that names files nobody can
find must say so — "attach them again" — instead of failing silently.

**Check.** `TaskChatsTests.filesSavedByAnEarlierBuildAreRecoveredForAFollowUp` strips
`sourceAttachments` and `attachmentSourceMessageID` from the store, reloads, and reads the file.

## 2026-12-08 — two replies staged the same upload because neither waited for the other

**Symptom.** Two members on the same computer copied the same files twice.

**Cause.** The staged copy was recorded at staging time, but two replies that launched before either
transfer returned both read an empty cache and both created a guest batch. Recording earlier does not
help when the second reader arrives before the first write.

**Rule.** Share the transfer while it is in flight, not only after it lands. Reserve the staging key
(`TaskChats.stagingInFlight`) before launching, let the second reply wait in the queue, and release
the reservation on record, on turn end, and on any path that skips or defers the reply — otherwise a
failed turn leaves the next reply waiting forever.

**Check.** `TaskChatsTests.aSecondReplyWaitsForTheTransferThatIsAlreadyInFlight` launches the first
reply, finishes no transfer, and asserts a second advance started exactly one transfer before the
copy existed and reused it after.

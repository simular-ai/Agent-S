# Process

Mistakes about how a change is verified, reviewed and merged, rather than about the product.

## 2026-12-17 — CI accepted the invalid-password fixture

**Symptom.** The macOS CI runner kept the password that `MacOSVMTests` expected it to replace.

**Cause.** `replacesAnInvalidGuestPasswordAndKeepsTheValidatedPassword` relied on Virtualization's
password composition rules, which differed between the developer Mac and the CI runner.

**Cost.** The test failed in CI even though Agent S correctly kept a password the host accepted.

**Rule.** Exercise the replacement path with a password beyond the framework's byte limit.

**Check.** `swift test` verifies that the replacement passes validation, is written to disk, and
is reused when provisioning options are read again.

## 2026-12-07 — merging past the review requirement

**Symptom.** Two PRs in a row were merged by the author with the admin override, because `main`
requires one approving review and GitHub will not let an author approve their own PR.

**Cause.** `enforce_admins` is off and no CI checks are configured, so the only gate left is the
local test suite. That made the override available and the shortcut easy.

**Cost.** The change shipped without a second reader. On the second PR the author's own report
contained a claim that was too broad (see
[the in-app harness claim](macos-attachments.md#2026-12-07--one-route-was-verified-and-all-of-them-were-described)),
which a reviewer would likely have caught.

**Rule.** Do not use the admin override to merge. If a review is required, ask another agent or the
user to review, and wait. If the change is genuinely urgent, say so and let the user decide.

**Check.** `gh pr view <n> --json reviews` shows an approving review from someone other than the
author before the merge commit exists.

## 2026-12-07 — a count reported without a timestamp

**Symptom.** The number of junk task records was reported as 67, then 75 in the next message, with
no explanation of the change.

**Cause.** The running build was still creating them while the count was being read, and the two
numbers came from two different reads.

**Cost.** A moving number reads like an unreliable measurement, which casts doubt on the rest of the
report.

**Rule.** State when a count was taken, and what could have changed it since.

**Check.** Every count in a report carries the time it was read.

## 2026-12-08 — the tests stopped before the turn ran

**Symptom.** Two review rounds in a row, the tests passed and the production path was still broken.
The second-member test stopped at the launch callback; nothing ever ended a turn, so nothing ever ran
`finalizeTurn` — which is exactly where the room's files were being deleted.

**Cause.** Every group-chat attachment test was written against `TaskChats.advance(agents:launch:)`
with a closure that returned `.started` and did nothing else. That proves which attachments the room
*chose*, and proves nothing about what survives the turn. The stand-in also hid a real bug the first
time: a fix that recorded local paths as guest copies would have made the next turn name no file.

**Cost.** Two review cycles, and a fix reported as done that a real reply would have failed.

**Rule.** Cover the lifecycle the user hits, not the decision point that is easy to call: stage the
files, hand them over, run the cleanup the real turn runs (`ChatAttachments.discard`,
`restoreConversationAttachments`), reload from disk, and read the file's contents. When a callback is
the only way production reaches the room, invoke that callback in the test — a closure that returns
`.started` never will.

**Check.** `TaskChatsTests.aThisMacFollowUpReadsTheRoomsFilesAfterTurnCleanupAndReload` calls
`reusingInPlace()`, `discard()`, rebuilds `TaskChats` from the same folder, and asserts the file can
still be read. `twoMembersOnTheSameComputerStageTheFilesOnce` counts staging operations rather than
asserting that a path was passed.

## 2026-12-08 — the fixture performed the production steps itself

**Symptom.** A review round passed 38 focused tests and still shipped three defects: a This Mac
follow-up that named a file the turn had already deleted, a second member that copied the same
upload twice, and a cached copy trusted after the guest lost it.

**Cause.** Two fixtures stood in for production instead of driving it. The This Mac test called
`ChatAttachments.reusingInPlace()` and `discard()` itself and never invoked `finalizeTurn` or a
harness dispatch, so it proved the room chose the right batch and nothing about what survives a real
turn. The concurrent test completed staging synchronously *inside* the launch closure, so the second
launch always saw a finished transfer; the case where both launches happen before either transfer
returns was never executed.

**Cost.** A third review round, and two of the five findings were about behaviour the tests were
supposed to cover.

**Rule.** A stand-in may not perform a step the production path performs. If the room only learns
something through a callback, call that callback. If the bug is about two things happening at once,
hold the first one open — a synchronous stand-in cannot represent an in-flight operation.

**Check.** `TaskChatsTests.aFollowUpStillWorksAfterTheTurnEndsThroughItsOwnCallback` ends the turn
through `session.onTurnEnded` and reloads from disk. `aSecondReplyWaitsForTheTransferThatIsAlreadyInFlight`
launches the first reply, leaves its transfer unfinished, and asserts only one transfer started.
Neither test performs the cleanup or the staging itself.

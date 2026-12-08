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

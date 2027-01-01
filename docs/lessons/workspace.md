# Workspace instructions

What an agent is told about the folder it works in, and what is written into that folder.

## 2026-12-08 — every working folder was described as Agent S

**Symptom.** Nothing shipped: caught in review of PR #453. The card that a fresh agent would read in
an app-managed folder said `Repository: …/mac-agents/<id>/work`, `Build: swift build, run in
app/macos`, `Test: swift test, run in app/macos`, and "start with `LESSONS.md`" — in a folder that
holds no repository, no `Package.swift` and no `LESSONS.md`. Codex with a user-selected folder got
the same Agent S instructions, whatever project that folder was.

**Cause.** `WorkspaceCard.thisMacProject(repoPath:)` took one argument and returned constants for the
other four values. Every call site passed the folder the turn happened to start in, so the card
described Agent S no matter where the agent was.

**Cost.** One review round, and the first version of the PR would have written wrong build and test
commands into every agent's folder — the exact failure the card exists to prevent.

**Rule.** A card value is either read from the folder or a standing rule. Never a constant that
happens to be true of this repository. Commands are only described for a repository that was found,
so a folder the user picked that merely *contains* projects is not described as one of them.

**Check.** `WorkspaceCardTests.anEmptyWorkingFolderIsNotDescribedAsAProject` (no repository, no
commands, no `LESSONS.md`), `aSwiftRepositoryIsDescribedByItsOwnPathAndCommands` (repository found
from a subfolder, `swift build (in app/macos)`), `aNodeProjectIsDescribedByTheScriptsItDeclares`
(only the scripts `package.json` declares).

## 2026-12-08 — the card's name existed before its contents did

**Symptom.** Review of PR #453: `O_CREAT | O_EXCL` publishes the name first and writes the bytes
second, so a second turn that found `EEXIST` could open and read an empty or half-written card.
Reproduced before fixing: the new test observed 3 half-written reads against the old code.

**Cause.** `WorkspaceCard.writeIfAbsent` used the exclusive create as both the lock and the write. The
exclusion was right; the publication was not one step. The original concurrency test only read the
file after all 16 writers had returned, so it could not see the window at all.

**Cost.** A latent wrong-instruction window on the first turn in any folder, in the one place
(concurrent replies in one folder) the exclusive create was added for.

**Rule.** Publish a file atomically or not at all: write and `fsync` a temporary file in the same
folder, then `renamex_np(…, RENAME_EXCL)` it into place. Both halves need a test — that exactly one
writer wins, and that what a loser can read is always whole.

**Check.** `WorkspaceCardTests.concurrentTurnsPublishExactlyOneWholeCard` and
`aCardIsNeverVisibleHalfWritten`, which fails on the old implementation.

## 2026-12-08 — a route was described that had no wiring

**Symptom.** Review of PR #453: "the PR adds no prompt wiring for the five fields". The doc comment
said Claude Code gets the same facts through its system prompt; nothing put them there.

**Cause.** Two separate wrong assumptions. `AgentSession.startClaudeInApp` installed the card into
`mac-agents/<id>/work`, but the process starts in `$HOME` on the local-model route, so the file was
in neither the folder Claude reads nor the folder it starts in; and no `CLAUDE.md` is written
anywhere. The bundled DeepSeek harness has no reference to `AGENTS.md` at all — `grep -rn "AGENTS\.md"`
over `/Applications/Agent S.app/Contents/Resources/DeepSeek/node_modules` matches only zod's own
files — so the file was inert there too. Only Codex reads it.

**Cost.** A claim in the PR body that a harness route was supported when it received nothing.

**Rule.** Name the route that was verified and say what it does not cover. File delivery is for the
harness that documents reading the file; everything else gets the facts in its prompt.

**Check.** `WorkspaceCardTests.aThisMacClaudeTurnLaunchesWithTheCardInItsSystemPrompt` reads the
`--system-prompt` value out of `MacClaudeCommand.arguments(mcpConfig:)` — the arguments the turn is
actually launched with. Not covered: a live model quoting the card, and Claude over SSH to a Box,
which is unchanged and still gets no card.

## 2026-12-09 — the atomic-write check reported a missing card

**Symptom.** The macOS CI run failed with a missing `AGENTS.md` in the atomic-publication fixture.

**Cause.** `WorkspaceCardTests.aCardIsNeverVisibleHalfWritten` stopped polling after ten seconds
and read the destination without checking whether the writer had finished or returned an error.

**Rule.** Observe the destination while the writer runs, await the write result before checking the
final file, and let the test timeout bound the whole operation. Propagate any writer error.

**Check.** `WorkspaceCardTests.aCardIsNeverVisibleHalfWritten` checks that any observed card is
complete and that the published file contains the expected bytes.

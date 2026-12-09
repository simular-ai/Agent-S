# Desktop UI regression guide

Use this guide when changing the desktop UI flows covered below.
The [group chat](group-chat.md) and [attachment](macos-attachments.md) lessons cover related
transcript, routing, saved state, and file issues.

## Behaviour to preserve

| User-visible problem | Expected behaviour | Regression check and current coverage |
| --- | --- | --- |
| The composer and scrolling became sluggish during parallel runs. | Decode native process output away from the UI thread. Batch text and progress publication and preserve event order when flushing before tools, approvals, and completion. Build the full activity transcript only when expanded. | [#454](https://github.com/simular-ai/Agent-S/pull/454), `AgentSessionStreamTests` checks publication count, text isolation, and flush order. For input latency, profile typing and scrolling in a long room with four active streams. Live input latency remains unmeasured. |
| Streaming rows resized repeatedly and completed replies appeared above newer messages. | Keep collapsed activity to one line. Append each finished reply after existing messages, in completion order. Preserve the request it answers. | [#449](https://github.com/simular-ai/Agent-S/pull/449), `TaskChatLiveStatusTests` and `TaskChatsTests`. Stream two replies, send a newer message, finish the second run first, then reload. Assert one complete reply per run, in completion order, with its original request ID. |
| A long transcript went blank or moved the user away from their reading position. | Restore legacy messages in stored order. Sending from history reveals the new message and live status. Streaming respects manual scrolling, and layout changes keep the viewport inside the document. | `TaskChatTranscriptScrollTests` hosts the native scroll view in light and dark mode. `TaskChatTests.storedOrderBecomesAnExplicitOrderWithoutLosingAnything` covers legacy order. |
| An answer to an older request could lose the context that explains it. | Show the explicit reply target when present. Show the original request for a non-adjacent reply or live activity. Skip a redundant quote when the original request is immediately in context. | `TaskChatView.contextualQuotes` owns this display decision. In a native room, send A, send B while A is active, then finish A. Check the quote and click it to reveal A. Repeat with an explicit reply target and with an adjacent answer. `TaskChatTests.replyQuotePrefersTheChosenMessageOverTheRound` covers quote selection in the model. Native quote display still needs an automated check. |
| The sidebar duplicated controls and mixed tabs with a modal sheet. | Use one Computer control in the conversation header. Inside the panel, keep Computer and Tasks, plus Memory for group assignment where supported. Keep Close beside the tabs. | [macOS #450](https://github.com/simular-ai/Agent-S/pull/450), `SidebarTabsTests`. [Windows #452](https://github.com/simular-ai/Agent-S/pull/452), native `smoke.ps1 -CheckChatLayout` verifies actual sidebar controls and ordering. |
| Saved task rows copied the classifier's example title. | Derive titles from the source request. Recover affected older records on load and preserve unrelated titles. Cover both rooms and individual chat. | [#451](https://github.com/simular-ai/Agent-S/pull/451), `GroupChatTasksTests` and both saved-title recovery tests in `TaskChatsTests`. |
| Claude weekly usage could stay on “Waiting for usage” until a live turn supplied an event. | Refresh when the usage surface opens for an eligible subscription route. Only use the CLI's advertised built-in usage command and select the all-models weekly window. Keep account and computer routes separate. | [#455](https://github.com/simular-ai/Agent-S/pull/455), `WeeklySubscriptionLimitTests` covers CLI gating and parsing. Smoke-test the panel and group usage before a turn on This Mac and on a signed-in sandbox. The live sandbox lookup remains unverified. |

## Open problems

These scenarios describe the desired acceptance checks for a future fix.

| User-visible problem | Code and acceptance check |
| --- | --- |
| Selecting an agent reply as a quote can cause explicit mentions to be ignored. | `TaskChatRouting.addressedRecipients` returns the quote author before parsing mentions. Agree on how explicit addressees and the quote author combine, then test sending a plain quote, a quote with one mention, and a quote with multiple mentions through the composer into the room queue. Check the actual recipients and retained quote. The existing routing test pins current quote precedence. |
| “Steer current work” is disabled for quoted agent replies. | `TaskChats.busyOffers` disables quoted steering because `steerTaskRun` sends text only. A fix should preserve the exact quote and check the active run identity before enabling steering. Verify Wait retains the chosen member, Clone requires an explicit choice, and attachments or unsupported routes still take a supported path. Check visible feedback when steering succeeds or fails. |
| An email draft with an unknown recipient can leave the user with a disabled Send button and no recovery prompt in the card. | `ChatEmailDraft.init(reply:)` expects a single fenced card, `ChatReplyContent` chooses either that card or Markdown, and the Send button checks only for a blank recipient. Reproduce with a missing address while the subject and body are known. The user should be able to resolve or enter the address without losing the draft. Check malformed recipients, multiple addresses, literal edited fields, and that composing or resolving the address never sends the message. Test both macOS chat surfaces. Windows has no native email draft card at this baseline. |

## Verification for UI changes

1. Take the smallest reproducible user flow and exercise it through the production entry point.
   Replay a synthetic transcript, stream, or provider response at the boundary. Drive the same
   completion, cleanup, and reload callbacks the app uses. Confirm the test fails with the
   regression present and passes with the fix.
2. Use native checks for layout and input. Assert what matters such as visible controls, focus,
   scroll position, and row placement. Capture review screenshots with synthetic data and check the
   entire frame for private information. Test the affected routes and include narrow windows, long
   history, or parallel agents when they trigger the bug.
3. For performance, count UI publications in a fixed event replay. Measure input latency separately
   in the native app under the same workload before and after a change. Record the workload,
   hardware model, and OS version when reporting timings.
4. Run the applicable suite from the repo root. Windows already runs its Core tests, native
   startup, and chat layout smoke checks in [Windows app CI](../../.github/workflows/windows-app.yml).
   [macOS app CI](../../.github/workflows/macos-app.yml) runs the full Swift suite on Xcode 27 for
   macOS app changes.

   ```sh
   app/macos/scripts/test.sh --filter 'AgentSessionStreamTests|TaskChatsTests|TaskChatTranscriptScrollTests|TaskChatLiveStatusTests|TaskChatTests|SidebarTabsTests|GroupChatTasksTests|WeeklySubscriptionLimitTests|[eE]mailDraft'
   app/macos/scripts/test.sh
   dotnet run --project app/windows/AgentS.Core.Tests -c Release
   ```

5. Report test results and native or account coverage in the PR. Extend durable tests where the
   suite missed a bug. Reviewers should confirm the matching platform check passed for the head
   commit. Keep credentialed usage and production-computer checks separate from the deterministic
   PR suite.

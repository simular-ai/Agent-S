# Desktop UI regression guide

Use this guide when changing the desktop UI flows covered below.
The [group chat](group-chat.md) and [attachment](macos-attachments.md) lessons cover related
transcript, routing, saved state, and file issues.

## Behaviour to preserve

| User-visible problem | Expected behaviour | Regression check and current coverage |
| --- | --- | --- |
| Gmail setup required Terminal commands. | In Context settings, allow a Desktop OAuth JSON file and browser sign-in with read-only Gmail access. Keep the existing authorized-account option. | `GmailAuthorizationTests` checks the requested scope. With gog installed, select a test client, verify the replacement warning, sign in and check inbox sync. Check Slack channel selection and GitHub token guidance in Context. Live checks pending. |
| Queued group replies hid the reason in a tooltip. | Show the reason inline and wrap long text. Keep the generic fallback and agent selection status. | `TaskChatLiveStatusTests` checks status text. Queue a reply while another agent holds the computer, narrow the window, and check wrapping and cancellation. |
| The composer and scrolling became sluggish during parallel runs. | Decode native process output away from the UI thread. Batch text and progress publication and preserve event order when flushing before tools, approvals, and completion. Build the full activity transcript only when expanded. | [#454](https://github.com/simular-ai/Agent-S/pull/454), `AgentSessionStreamTests` checks publication count, text isolation, and flush order. For input latency, profile typing and scrolling in a long room with four active streams. Live input latency remains unmeasured. |
| The composer stalled as multiple macOS group replies finished. | Prepare the run record and room snapshot off the main actor. Commit replies in completion order, refresh the snapshot after intervening edits, and route handoffs only after the save. | `TaskChatsTests.concurrentStreamedRepliesStayWithTheirRequestsInCompletionOrderAfterReload` exercises the harness callbacks and reloads the stored transcript. |
| Streaming rows resized repeatedly and completed replies appeared above newer messages. | Keep collapsed activity to one line. Append each finished reply after existing messages, in completion order. Preserve the request it answers. | [#449](https://github.com/simular-ai/Agent-S/pull/449), `TaskChatLiveStatusTests` and `TaskChatsTests`. Stream two replies, send a newer message, finish the second run first, then reload. Assert one complete reply per run, in completion order, with its original request ID. |
| One failed step made a completed Windows activity group look entirely failed. | Show a green check and a neutral failure count when the group has finished with at least one successful step. Keep the error status for groups with failures and no successful steps. | Run the native fixture in app/windows/scripts/smoke.ps1 with the CheckActivityStatus switch. It checks the rendered colors and visible failure counts for mixed and all-failed groups. |
| A long transcript went blank or moved the user away from their reading position. | Restore legacy messages in stored order. Sending from history reveals the new message and live status. Streaming respects manual scrolling, and layout changes keep the viewport inside the document. | Run `app/macos/scripts/test.sh --filter TaskChatTranscriptScrollTests` locally for the native light and dark checks. GitHub Actions skips the intermittent offscreen send-and-stream test and still runs the clamping and gesture checks. `TaskChatTests.storedOrderBecomesAnExplicitOrderWithoutLosingAnything` covers legacy order. |
| Resizing the chat beside a computer panel left a gap after a long Markdown code block. | Keep the copy control and next message close to the rendered end of the reply as the chat widens and narrows. Measure with a separate text view so speculative widths cannot rewrap the displayed text. | [#470](https://github.com/simular-ai/Agent-S/pull/470), `ChatMarkdownLayoutTests.resizingSplitViewKeepsTheFollowingMessageCloseToTheCodeBlock` drives the native divider with a long code-block reply in the transcript. The fixture reproduces the extra space with the pre-#470 renderer. |
| Wide Markdown tables split across lines and scrambled columns in macOS chat. | In `ChatMarkdown`, keep a table in columns only when its tab stops and styled cell text fit the proposed reply width. Stack wider tables as labeled rows with selectable text and intact links and code. | `ChatMarkdownLayoutTests.tablesStackIndependentlyAndReturnToColumnsWhenResized` renders both sizes and checks that resizing restores the grid without losing text or changing the space before the following message. |
| Sent image previews stacked even when there was room beside them. | In `ChatMessageAttachments`, show consecutive previews in a right-aligned row and keep each filename with its preview. Wrap to another row when the transcript narrows. | `ChatAttachmentLayoutTests` renders both macOS message rows with synthetic images and checks placement before and after narrowing the transcript. |
| Codex and Claude Code avatars showed only initials. | Use the configured harness logo as the default avatar across computers. Keep custom pictures and initials for other harnesses. | `AgentAvatarTests` renders the production SwiftUI avatar with the same display name on each harness. `TaskChatTests.keepsSenderIdentityAndTimestampsWhenMessagesAreSaved` checks saved replies with and without harness metadata. |
| The colored Codex mark clashed with its avatar background. | Render the OpenAI knot in whichever of black and white has higher contrast against the avatar color. | `AgentAvatarTests` renders the production avatar on orange and black backgrounds in both macOS appearances. |
| An answer to an older request could lose the context that explains it. | Show the explicit reply target when present. Otherwise show the original request for an agent reply or live activity. | `TaskChatReply.quotedMessageID` chooses the target for completed messages. In a native room, send A, send B while A is active, then finish A. Check the quote and click it to reveal A. Repeat with an explicit reply target. `TaskChatTests.replyQuotePrefersTheChosenMessageOverTheRound` covers quote selection in the model. Native quote display still needs an automated check. |
| The sidebar duplicated controls and mixed tabs with a modal sheet. | Use one Computer control in the conversation header. Inside the panel, keep Computer and Tasks, plus Memory for group assignment where supported. Keep Close beside the tabs. | [macOS #450](https://github.com/simular-ai/Agent-S/pull/450), `SidebarTabsTests`. [Windows #452](https://github.com/simular-ai/Agent-S/pull/452), native `smoke.ps1 -CheckChatLayout` verifies actual sidebar controls and ordering. |
| Sidebar rows gave no pointer feedback, and row actions were only in a context menu. | In the macOS conversation sidebar, highlight unselected rows on hover and show the ellipsis for agent and group chat rows on hover or keyboard focus. Keep the selection highlight stronger. | In Agent S Dev, move the pointer from a selected row to an unselected agent and group chat. Open each ellipsis menu and check the same actions are available on right-click. With macOS Keyboard navigation on, move the pointer away, Tab to a row and its menu, and open the menu with Space. |
| The **Runs** menu called the Linux VM **Sandbox on This Mac** and hid the macOS choice in a second control. | List **Linux Sandbox** and **macOS Sandbox** directly in **Runs** on compatible hosts. Selecting **macOS Sandbox** starts provisioning and opens the desktop. | Open **Runs** in **New Agent** and verify both options appear together. Verify **Linux Sandbox** shows the agent form. Repeat in first-run setup. During macOS setup, check download progress, restore, and first boot. `MacOSVMTests` checks that a failed restore leaves no installed guest and the next attempt can complete. |
| OpenRouter setup required creating and copying a key by hand. | In first-run setup, New Agent, settings, and chat recovery, offer **Connect OpenRouter** to create and save a key after browser approval. Keep manual entry available. | `OpenRouterOAuthTests` drives the loopback callback and mocked key exchange. In the macOS app, test browser approval, cancellation, and manual entry, then reopen settings to confirm the key was saved. Live account approval is pending. |
| Computer open work lived below the screen and was missing from a group's Action Items tab. | Put computer approvals and open work in the existing Action Items tab in individual and group chats. Keep work tied to its owner and use the same open count in the tab and list. | `ActionItemsTests` exercises the merged presentation and count. In the app, compare the Computer and Action Items tabs before and after switching from an individual chat to a group with that agent. |
| Saved task rows copied the classifier's example title. | Derive titles from the source request. Recover affected older records on load and preserve unrelated titles. Cover both rooms and individual chat. | [#451](https://github.com/simular-ai/Agent-S/pull/451), `GroupChatTasksTests` and both saved-title recovery tests in `TaskChatsTests`. |
| The account model picker hid the available Claude Code and Codex models. | Load the harness catalog for the agent’s computer and account in creation, Agent Settings, and the chat model menu. Show names, exact IDs, descriptions and the reported default. Keep Automatic and manual entry available, and apply changes to the next turn in the same account session. | `HarnessModelCatalogTests` checks selectable Codex rows and Claude defaults, aliases and older models. `AgentSessionStreamTests.accountModelSelectionsPersistIndependentlyOfTheActiveHarness` checks persisted choices. Open the picker on This Mac and in a running sandbox, search by ID, select a model, then reopen it to check the selection. |
| Account model choices include a thinking level. | Show the selected model’s reported levels in the same picker. Require a specific model for a Codex override because the profile or workspace can set the model when it is Automatic. Remember the level per model and apply it to the next reply, including on a resumed thread. Automatic uses the harness settings. | Open the picker from New Agent, Agent Settings, and chat on This Mac and a running Linux Sandbox. Switch between models with different levels, set a level, then return to Automatic and send again in the same conversation. Catalog, persistence, and sandbox command construction are covered by Swift tests. |
| Claude weekly usage could stay on “Waiting for usage” until a live turn supplied an event. | Refresh when the usage surface opens for an eligible subscription route. Only use the CLI's advertised built-in usage command and select the all-models weekly window. Keep account and computer routes separate. | [#455](https://github.com/simular-ai/Agent-S/pull/455), `WeeklySubscriptionLimitTests` covers CLI gating and parsing. Smoke-test the panel and group usage before a turn on This Mac and on a signed-in sandbox. The live sandbox lookup remains unverified. |
| A stopped sandbox ended a group request with a plain notice. | Offer **Turn on sandbox** or **Resume sandbox** in that notice. Automatically assigned requests move to an available member on another computer. Direct mentions keep their intended recipient. | `TaskChatsTests.offlineSandboxReassignsAutomaticRequestsButKeepsDirectMentions` and `offlineSandboxWithOnlySandboxMembersOffersPowerWithoutRetrying`. In a native group with a stopped sandbox, mention its agent and click the inline button. Check that startup begins and the button clears. Repeat with an automatically assigned sandbox request and an available member on another computer. Verify that the original request starts once on the replacement. |
| A quoted reply could ignore explicitly mentioned members. | Retain the quoted member and include resolved mentions. | [#468](https://github.com/simular-ai/Agent-S/pull/468), `TaskChatTests.aQuotedReplyReachesTheQuotedAgentAndAnyoneItNames`. |
| A reply with notes around an email draft displayed code and escaped line breaks. | Recognize a single complete email draft fence in a macOS agent reply. Render the surrounding Markdown in order and keep the newest draft editable after reload. | `emailDraftRecognizesOneCardBetweenMarkdownParagraphs`, `emailDraftRejectsQuotedNestedAndAmbiguousBlocks`, `emailDraftCardAppearsBetweenNotesWithAnEditableBody`, `transcriptOnlySelectsItsNewestAssistantDraftForEditing`, and `TaskChatTests.quoteBodyFallsBackToAttachmentsAndHidesDraftSource`. |
| A non-agent @handle disabled Send in group chat. | Preserve unknown handles in the message and route to the resolved members or the normal group responder. Return can complete a visible suggestion. Send posts the draft as typed. | `TaskChatsTests.nonAgentMentionsSendAndPreserveTheirText` verifies submission, transcript text, and dispatch. In a native room, try Return with `Ask @alice`, then click Send with a trailing handle that overlaps an agent suggestion. Check that the transcript preserves both drafts. |
| The Slack Feed looked stale while newer channel messages were already in the local cache. | Open the Feed on Latest and show the newest synced messages first. Keep unaddressed, priority-ranked messages available in Requests. Show Slack throttling as a temporary pause. | `SlackSyncTests.aPartialHistoryFetchKeepsTheCursorUntilTheMissingPageArrives` checks that a throttled catch-up resumes without replaying its first page. In a connected macOS app, watch for a new plain channel message in Latest and check that a separate unaddressed request still appears in Requests. The native check is pending. |
| Slack replies used a tall draft card and the Feed hid the conversation around a post. | Fit short drafts to a few lines and show the sent text without an editor. Mark a message Replied when the connected account has replied after it. Show thread and nearby channel posts in both surfaces, refresh the thread when drafting, and sort new replies by their own time in Latest. Use a separate channel link. | `shortSlackReplyDraftAndSentMessageStayCompact` measures the native card. `slackSyncAddsThreadRepliesToLatestWithoutSkippingChannelPosts` replays a throttled thread fetch, checks context in the prompt, and verifies replies never skip channel history. `slackReplyReceiptMarksTheOriginalWithoutAdvancingTheChannelCursor` checks the persisted marker. With a connected workspace, expand a post, receive a new reply in Slack, draft from that post, then send and verify the Replied marker. Click the channel name to verify it opens the channel. The live workspace check is pending. |
| Group chat member rows hide the model, machine, and provider behind the Profile popover. | In New group chat and Manage members, show each member's name, configured model, execution machine in text, and provider on the row itself. | Open New group chat with synthetic members configured with different models, machines, and providers. Check that each row shows all three values with the Profile popover closed. Save, reopen the group, and repeat in Manage members. The UI fix and native check are pending. |

The member status update removed the route caption from `TaskChatMemberLine` in
`TaskChatView.swift`. The Profile popover still displays the configured route. The row's
computer icon leaves the execution machine unnamed. [PR #448](https://github.com/simular-ai/Agent-S/pull/448)

## Open problems

These scenarios describe the desired acceptance checks for a future fix.

| User-visible problem | Code and acceptance check |
| --- | --- |
| A busy member prompts even with Auto approve selected. | Auto approve routes follow-ups to the running turn and independent tasks to a supported clone. Check both approval modes and unavailable steering with `TaskChatsTests.busySandboxMemberStartsAnExplicitCloneInParallel`. |
| “Steer current work” is disabled for quoted agent replies. | `TaskChats.busyOffers` disables quoted steering because `steerTaskRun` sends text only. A fix should preserve the exact quote and check the active run identity before enabling steering. Verify Wait retains the chosen member, Clone requires an explicit choice in Ask for approval mode, and attachments or unsupported routes still take a supported path. Check visible feedback when steering succeeds or fails. |
| An email draft with an unknown recipient can leave the user with a disabled Send button and no recovery prompt in the card. | The Send button checks only for a blank recipient. Reproduce with a missing address while the subject and body are known. The user should be able to resolve or enter the address without losing the draft. Check malformed recipients, multiple addresses, literal edited fields, and that composing or resolving the address never sends the message. Test both macOS chat surfaces. Windows has no native email draft card at this baseline. |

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
   Run the full Swift suite on Xcode 27 for macOS app changes.

   ```sh
   app/macos/scripts/test.sh --filter 'AgentSessionStreamTests|TaskChatsTests|TaskChatTranscriptScrollTests|TaskChatLiveStatusTests|TaskChatTests|SidebarTabsTests|GroupChatTasksTests|WeeklySubscriptionLimitTests|[eE]mailDraft'
   app/macos/scripts/test.sh
   dotnet run --project app/windows/AgentS.Core.Tests -c Release
   ```

5. Report test results and native or account coverage in the PR. Extend durable tests where the
   suite missed a bug. Reviewers should confirm the matching platform check passed for the head
   commit. Keep credentialed usage and production-computer checks separate from the deterministic
   PR suite.

## 2026-12-17 — signed-out Codex hid its model catalog

**Symptom.** The Linux Sandbox Codex picker showed only Automatic while Codex could report a catalog.

**Cause.** The picker asked for `model/list` only after `account/read` reported a ChatGPT account.

**Cost.** Users could not browse model names, IDs, or descriptions before signing in.

**Rule.** Query the harness catalog independently of authentication. Show ChatGPT sign-in
status alongside the models Codex reports.

**Check.** `CodexAccountModelCatalogTests` drives the app's subprocess connection with signed-in,
signed-out, and failing account responses. Each case must load both pages of models. To check the
native picker, open New Agent, select Linux Sandbox and the Codex account on a running sandbox,
and open Model. A signed-out profile should show the catalog and a signed-out status together.

## 2026-12-17 — signed-out Claude Code hid its model catalog

**Symptom.** The Claude Code picker showed only Automatic before sign-in.

**Cause.** The model parser required a subscription plan from Claude Code initialization, which
returns first-party model aliases even when the profile is signed out.

**Cost.** Users could not browse Claude Code’s available aliases before connecting an account.

**Rule.** Read the first-party catalog independently of sign-in and show the account status beside
it. Keep the subscription requirement for weekly usage.

**Check.** `HarnessModelCatalogTests.listsClaudeModelsBeforeSignInWithoutEnablingSubscriptionUsage`
replays signed-out initialization. In New Agent or Agent Settings, open Model for a signed-out
Claude Code account on This Mac and on a running Linux Sandbox. Check that the picker shows
Automatic and the reported aliases alongside the signed-out status.

## 2026-12-17 — group reply completion stalled the macOS UI

**Symptom.** A burst of completed replies interrupted typing and scrolling in long group chats.

**Cause.** `TaskChats.complete` encoded each activity record and rewrote all saved rooms on the main
actor before handing off the next request.

**Cost.** A four-reply replay against 13.3 MB of synthetic history occupied the main thread for
151–207 ms. JSON encoding accounted for most samples.

**Rule.** Stage the files off the main actor and commit the atomic replacements in callback order.
Check the room and routing revision before committing so an intervening edit survives. Dispatch
dependent handoffs only after the transcript commit.

**Check.** Run `app/macos/scripts/test.sh --no-parallel --filter TaskChatsTests`. The two-reply
fixture checks that callbacks return before the save, a newer request survives, reply order and
attribution survive reload, and existing activity and handoff tests still pass. In the four-reply
replay, the callbacks returned in under 0.1 ms in total while the saves finished in the background.

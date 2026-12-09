# Slack context

Agent S can follow a few Slack channels and hand an agent a compact transcript of what was said
there, so an agent doesn't have to go and read Slack through a browser mid-turn.

## What is here

| Piece | File | What it owns |
|---|---|---|
| Calls | `app/macos/Sources/AgentSCore/SlackAPI.swift` | `conversations.list`, `conversations.history`, `chat.postMessage`, `auth.test` — over a `SlackTransport` so tests need no network |
| Store | `app/macos/Sources/AgentSCore/SlackInbox.swift` | Followed channels, one cursor per channel, an append-only JSONL transcript, `digest()` |
| Routine | `app/macos/Sources/AgentSCore/SlackSync.swift` | `tick()` pulls only what came after each cursor; `SlackRoutine` repeats it on an interval |

## Ground rules

- **The token is a Keychain item, never a file.** Message text is what is stored, not credentials.
- **Only channels the token's user is a member of.** `conversations.list` is filtered on
  `is_member`, so a channel the app can't read is never followed.
- **Only what is new is fetched.** Each channel keeps its newest `ts`; the next call sends it as
  `oldest`. Messages are de-duplicated on `(channel, ts)`, so a repeat tick adds nothing.
- **Nothing is stored for ever.** Retention is 30 days and the transcript is capped at 5,000
  messages; `prune()` rewrites the file when it drops any.
- **Retention applies at insert too.** A message older than the window is refused rather than
  written, which is what `aMessagePastTheRetentionWindowIsRefused` pins down.
- **Noise subtypes are dropped**: joins, leaves, renames, edits, deletions. A file share with no
  text becomes `[shared a file]` so the row still reads as something.

## Privacy

Slack text is local until an agent is handed it. Once `digest()` is put in a prompt it leaves the
Mac exactly like any other prompt content — for a hosted model, that means it goes to the model
provider. Two consequences worth keeping:

1. Follow channels deliberately; `#board-only` is not the same decision as `#random`.
2. The transcript is readable by anything running as the same user (plain JSONL in Application
   Support, like the rest of the app's state). It is not encrypted at rest.

## Scopes

`SlackAPI.userScopes` is the list a Slack app must be granted: `channels:read`,
`channels:history`, `groups:read`, `groups:history`, `chat:write`, `users:read`.

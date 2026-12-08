# Lessons by area

Start here before changing code. Choose the topic matching the code **and the behaviour** you will
change, read its entries, and follow their rules and checks. Cross-area work needs every affected
topic; do not load all of them into context by default.

Latest attachment regression: [the room's copy was deleted at the end of the turn](docs/lessons/macos-attachments.md#2026-12-08--the-rooms-copy-was-deleted-at-the-end-of-the-turn-that-used-it).

Latest group chat regression: [the newest attachment was handed to a follow-up about an older one](docs/lessons/group-chat.md#2026-12-08--the-newest-attachment-was-handed-to-a-follow-up-about-an-older-one).

Latest process mistake: [the tests stopped before the turn ran](docs/lessons/process.md#2026-12-08--the-tests-stopped-before-the-turn-ran).

| Area | Read when touching these paths or behaviors |
| --- | --- |
| [Attachments and staging](docs/lessons/macos-attachments.md) | `AgentS/Agent/ChatAttachments.swift`, `AgentSession.turnAttachments` / `stagedAttachmentPaths`, the guest staging and sweep commands, the Files panel; attaching files, follow-up turns, relaunch, room deletion, retention. |
| [Group chat state](docs/lessons/group-chat.md) | `AgentS/Agent/TaskChats.swift`, `AgentSCore/TaskChat.swift`, `AgentSCore/TaskChatResponder.swift`, `UI/TaskChatTranscriptScroll.swift`, `UI/ChatView.swift`; per-reply sessions, transcript order, assignment lessons, task records, the responder picker. |
| [Process](docs/lessons/process.md) | Anything about how a change is verified, reviewed and merged here. Read it before opening a PR. |

Paths are relative to `app/macos/` unless stated otherwise. They are discovery hints, not exclusive
ownership boundaries: if a helper affects several surfaces, search for its callers.

## Adding a lesson

Add the incident to its topic in the same PR as the fix, using the template and rules in
[docs/lessons/README.md](docs/lessons/README.md). Keep this file an index.

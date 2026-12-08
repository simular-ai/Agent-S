# Lessons by area

Start here before changing code. Choose the topic matching the code **and the behaviour** you will
change, read its entries, and follow their rules and checks. Cross-area work needs every affected
topic; do not load all of them into context by default.

Latest attachment regression: [a second member was never given the room's files](docs/lessons/macos-attachments.md#2026-12-07--a-second-member-was-never-given-the-rooms-files).

Latest group chat regression: [staged paths outlived the route that wrote them](docs/lessons/group-chat.md#2026-12-07--staged-paths-outlived-the-route-that-wrote-them).

Latest process mistake: [merging past the review requirement](docs/lessons/process.md#2026-12-07--merging-past-the-review-requirement).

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

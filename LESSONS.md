# Lessons by area

Start here before changing code. Choose the topic matching the code **and the behaviour** you will
change, read its entries, and follow their rules and checks. Cross-area work needs every affected
topic; do not load all of them into context by default.

Latest attachment regression: [a remembered copy was used without asking the computer](docs/lessons/macos-attachments.md#2026-12-08--a-remembered-copy-was-used-without-asking-the-computer).

Latest group chat regression: [the newest upload won a race against the quoted lineage](docs/lessons/group-chat.md#2026-12-08--the-newest-upload-won-a-race-against-the-quoted-lineage).

Latest workspace-instructions regression: [every working folder was described as Agent S](docs/lessons/workspace.md#2026-12-08--every-working-folder-was-described-as-agent-s).

Latest process mistake: [the fixture performed the production steps itself](docs/lessons/process.md#2026-12-08--the-fixture-performed-the-production-steps-itself).

| Area | Read when touching these paths or behaviors |
| --- | --- |
| [Attachments and staging](docs/lessons/macos-attachments.md) | `AgentS/Agent/ChatAttachments.swift`, `AgentSession.turnAttachments` / `stagedAttachmentPaths`, the guest staging and sweep commands, the Files panel; attaching files, follow-up turns, relaunch, room deletion, retention. |
| [Group chat state](docs/lessons/group-chat.md) | `AgentS/Agent/TaskChats.swift`, `AgentSCore/TaskChat.swift`, `AgentSCore/TaskChatResponder.swift`, `AgentSCore/ToolActivity.swift`, `UI/TaskChatTranscriptScroll.swift`, `UI/ChatView.swift`; per-reply sessions, transcript order, activity descriptions, assignment lessons, task records, the responder picker. |
| [Workspace instructions](docs/lessons/workspace.md) | `AgentSCore/WorkspaceCard.swift`, `AgentSCore/MacAgent.swift`, the `AGENTS.md` migration in `AgentSCore/GuestTools.swift`, `CodexAccountTurn.run`, `DeepSeekRuntime`, `AgentSession.startClaudeInApp`; what an agent is told about its folder, what is written into it, and which harness reads it. |
| [Desktop UI](docs/lessons/ui-ux.md) | macOS and Windows chat, composer, transcript, sidebar, streaming, email draft cards, and usage displays. |
| [Process](docs/lessons/process.md) | Anything about how a change is verified, reviewed and merged here. Read it before opening a PR. |

Paths are relative to `app/macos/` unless stated otherwise. They are discovery hints, not exclusive
ownership boundaries: if a helper affects several surfaces, search for its callers.

## Adding a lesson

Add the incident to its topic in the same PR as the fix, using the template and rules in
[docs/lessons/README.md](docs/lessons/README.md). Keep this file an index.

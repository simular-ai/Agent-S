import AppKit
import SwiftUI
import AgentSCore

/// A compact view of a This Mac conversation while the agent works in another app.
struct MacTurnPanelView: View {
    @ObservedObject var agent: AgentSession
    @Binding var draft: String
    @Binding var sendError: String?
    let isPanelKey: Bool
    let groupName: String?
    let showConversation: () -> Void
    let onSubmit: (String, @escaping (AgentSession.TaskSteeringResult) -> Void) -> Bool
    let onStop: () -> Void
    @FocusState private var composerFocused: Bool

    private enum ScrollTarget: Hashable {
        case row(String)
        case working
    }

    private struct TranscriptRevision: Equatable {
        let lastItem: ChatItem?
        let target: ScrollTarget?
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            transcript
            composer
        }
        .background(Theme.canvas)
        .environmentObject(agent)
        .onChange(of: isEditingDraft) { _, editing in agent.setMacComposerEditing(editing) }
        .onDisappear { agent.setMacComposerEditing(false) }
    }

    private var header: some View {
        let paused = groupName == nil ? agent.macControlPaused : agent.macTakeover
        let title = groupName.map { "\(agent.config.name) · \($0)" } ?? agent.config.name
        return HStack(spacing: 8) {
            Button(action: showConversation) {
                HStack(spacing: 8) {
                    AgentAvatar(config: agent.config, size: 30)
                        .accessibilityHidden(true)
                    Text(verbatim: title).font(.headline).lineLimit(1)
                    Image(systemName: "arrow.up.right.square")
                        .font(.caption2).foregroundStyle(.tertiary)
                        .accessibilityHidden(true)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(groupName.map { "Open group chat \($0)" } ?? "Open chat with \(agent.config.name)")
            .help("Open the full conversation")
            Spacer(minLength: 0)
            Button(paused ? "Resume" : (groupName == nil ? "Take over" : "Pause")) {
                if paused {
                    composerFocused = false
                    agent.setMacComposerEditing(false)
                    agent.setMacTakeover(false)
                } else {
                    agent.setMacTakeover(true)
                }
            }
            .buttonStyle(.borderedProminent)
            .tint(Theme.accent)
            .disabled(!agent.isRunning || agent.isStopping)
            .help(paused ? "Resume this agent’s Mac actions" : "Pause before this agent’s next Mac action")
            Button("Stop", role: .destructive, action: onStop)
                .buttonStyle(.bordered)
                .tint(.red)
                .disabled(!agent.isRunning || agent.isStopping)
        }
        .controlSize(.small)
        .padding(12)
    }

    private var transcript: some View {
        let items = agent.pendingPanelSteering.map { agent.items + [$0] } ?? agent.items
        let transcript = ChatTranscript(items)
        // Hide the scheduler's prompt while showing user messages sent as steering.
        let rows = transcript.rows.filter {
            if groupName != nil, case let .message(item) = $0.content, item.kind == .user {
                return item.isSteering == true
            }
            return true
        }
        let approval = agent.pendingMacApprovals.first
        let activityAtEnd: Bool
        if let last = rows.last, last.isCurrentTurn, case .activity = last.content {
            activityAtEnd = true
        } else {
            activityAtEnd = false
        }
        let showsWorking = agent.isRunning && !agent.isStopping && !agent.macControlPaused && approval == nil
        let showsWorkingRow = showsWorking && !activityAtEnd
        let target: ScrollTarget? = if groupName != nil, let last = rows.last,
                                      case let .message(item) = last.content, item.isSteering == true {
            .row(last.id)
        } else if let approval {
            .row(approval.id)
        } else if showsWorkingRow {
            .working
        } else {
            rows.last.map { .row($0.id) }
        }
        let revision = TranscriptRevision(lastItem: transcript.lastItem, target: target)
        return ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 9) {
                    ForEach(rows) { row in
                        ChatTranscriptRow(row: row,
                                          isRunning: agent.isRunning,
                                          showsWorking: showsWorking && activityAtEnd && row.id == rows.last?.id,
                                          onHandoffDecision: agent.decideHandoff)
                            .id(ScrollTarget.row(row.id))
                    }
                    if showsWorkingRow {
                        HStack(spacing: 8) {
                            ProgressView().controlSize(.small)
                            Text("Working…").foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 4).padding(.vertical, 6)
                        .id(ScrollTarget.working)
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .task(id: revision) {
                await Task.yield()
                guard !Task.isCancelled, let target = revision.target else { return }
                let isApproval = approval.map { target == .row($0.id) } ?? false
                proxy.scrollTo(target, anchor: isApproval ? .top : .bottom)
            }
        }
    }

    private var composer: some View {
        let status = composerStatus
        return VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .bottom, spacing: 6) {
                TextField(groupName == nil ? "Message \(agent.config.name)…" : "Steer \(agent.config.name)…",
                          text: $draft, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.callout)
                    .lineLimit(1...4)
                    .focused($composerFocused)
                    .onSubmit(submit)
                    .onKeyPress(.return, phases: [.down, .repeat]) { press in
                        let modifiers = press.modifiers.intersection([.shift, .command, .control, .option])
                        let window = NSApp.currentEvent?.window ?? NSApp.keyWindow
                        guard modifiers == .shift, let editor = window?.firstResponder as? NSTextView,
                              !editor.hasMarkedText() else { return .ignored }
                        editor.insertNewlineIgnoringFieldEditor(nil)
                        return .handled
                    }
                    .padding(.vertical, 6)
                    .disabled(isSendingSteering)
                Button(action: submit) {
                    Image(systemName: "arrow.up")
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(canSend ? Theme.onAccent : Color.secondary)
                        .frame(width: 28, height: 28)
                        .background(canSend ? Theme.accent : Theme.bubble, in: RoundedRectangle(cornerRadius: 7))
                }
                .buttonStyle(.plain)
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(!canSend)
                .accessibilityLabel("Send")
                .help(groupName == nil ? "Send message" : "Steer the current turn")
            }
            .padding(.leading, 8).padding(.trailing, 4).padding(.vertical, 4)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 9))
            .overlay {
                RoundedRectangle(cornerRadius: 9)
                    .strokeBorder(composerFocused && isPanelKey ? Color.accentColor : Theme.hairline)
                    .allowsHitTesting(false)
            }
            Text(status ?? " ")
                .font(.caption).foregroundStyle(.secondary).lineLimit(2)
                .accessibilityHidden(status == nil)
        }
        .padding(.horizontal, 12).padding(.bottom, 10)
    }

    private var trimmedDraft: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var isSendingSteering: Bool { agent.pendingPanelSteering != nil }
    private var canSend: Bool { !trimmedDraft.isEmpty && !agent.isStopping && !isSendingSteering }
    private var isEditingDraft: Bool { composerFocused && isPanelKey && agent.isRunning && !agent.isStopping }

    private var composerStatus: String? {
        if let sendError { return sendError }
        if isSendingSteering { return "Sending steering message…" }
        if agent.isStopping { return "Stopping the current turn…" }
        if groupName != nil {
            if !agent.isRunning { return "This turn has ended." }
            if !agent.supportsSteering { return "This turn doesn’t support steering." }
        }
        if isEditingDraft {
            return groupName == nil ? "Mac actions pause while you type." : "This agent’s Mac actions pause while you type."
        }
        let queued = agent.queuedFollowUps.count
        guard queued > 0 else { return nil }
        return queued == 1 ? "Follow-up queued" : "\(queued) follow-ups queued"
    }

    private func submit() {
        guard canSend else { return }
        sendError = nil
        guard onSubmit(trimmedDraft, { result in
            switch result {
            case .delivered: draft = ""
            case .notDelivered: sendError = "Couldn’t steer this turn. Your draft is still here."
            case .unconfirmed: sendError = "Delivery unconfirmed. Check the agent’s reply before retrying."
            }
        }) else {
            sendError = groupName == nil ? "Couldn’t send the message. Try again."
                : "This turn can’t accept steering right now. Your draft is still here."
            return
        }
        if groupName == nil { draft = "" }
        composerFocused = false
        agent.setMacComposerEditing(false)
    }
}

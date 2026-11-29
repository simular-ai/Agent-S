import AppKit
import SwiftUI
import AgentSCore

struct TaskChatSidebarSection: View {
    @EnvironmentObject private var taskChats: TaskChats

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            SideHeader(title: "Tasks", symbol: "checklist")
            ForEach(taskChats.rooms, id: \.id) { room in
                let selected = taskChats.selectedID == room.id
                Button { taskChats.select(room.id) } label: {
                    HStack(spacing: 12) {
                        TaskSidebarAvatars(members: room.members)
                            .accessibilityHidden(true)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(verbatim: room.title).font(.body.weight(.medium)).lineLimit(1)
                            Text(room.members.count == 1 ? "1 member" : "\(room.members.count) members")
                                .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        if taskChats.active?.taskID == room.id { ProgressView().controlSize(.small) }
                    }
                    .padding(.horizontal, 10).padding(.vertical, 7)
                    .background(selected ? Theme.bubble.opacity(1.6) : .clear, in: RoundedRectangle(cornerRadius: 12))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selected ? [.isSelected] : [])
            }
        }
    }
}

private struct TaskSidebarAvatars: View {
    @EnvironmentObject private var model: AppModel
    let members: [TaskChatMember]

    var body: some View {
        Group {
            if let first = members.first {
                if members.count == 1 {
                    avatar(first, size: 36)
                } else {
                    HStack(spacing: -8) {
                        ForEach(members.prefix(2)) { member in
                            avatar(member, size: 22)
                                .overlay { Circle().strokeBorder(Theme.canvas, lineWidth: 1.5) }
                        }
                    }
                }
            } else {
                Image(systemName: "bubble.left.and.bubble.right")
                    .foregroundStyle(.secondary)
            }
        }
        .frame(width: 36, height: 36)
        .overlay(alignment: .bottomTrailing) {
            if members.count > 2 {
                Text("+\(members.count - 2)")
                    .font(.system(size: 9, weight: .semibold, design: .rounded))
                    .padding(.horizontal, 4)
                    .frame(minWidth: 16, minHeight: 14)
                    .background(Theme.card, in: Capsule())
                    .overlay { Capsule().strokeBorder(Theme.hairline) }
            }
        }
    }

    private func avatar(_ member: TaskChatMember, size: CGFloat) -> AgentAvatar {
        if let agent = model.agents.first(where: { $0.id == member.id }) {
            return AgentAvatar(config: agent.config, size: size)
        }
        return AgentAvatar(name: member.name, avatarImage: nil, avatarColor: nil, size: size)
    }
}

struct TaskChatView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var taskChats: TaskChats
    @State private var drafts: [UUID: String] = [:]
    @State private var highlightedMember: UUID?
    @State private var hidesSuggestions = false
    @State private var editsTask = false
    @FocusState private var composerFocused: Bool

    private enum ScrollAnchor: Hashable {
        case end
    }

    private struct TranscriptRevision: Equatable {
        let roomID: UUID
        let lastMessage: UUID?
        let activeMember: UUID?
        let queued: Int
    }

    var body: some View {
        Group {
            if let room = taskChats.rooms.first(where: { $0.id == taskChats.selectedID }) {
                chat(room)
                    .sheet(isPresented: $editsTask) { TaskChatEditor(room: room) }
            }
        }
        .onChange(of: taskChats.selectedID) {
            composerFocused = false
            highlightedMember = nil
            hidesSuggestions = false
        }
    }

    private func chat(_ room: TaskChatRoom) -> some View {
        let draft = draftBinding(for: room.id)
        let suggestions = mentionSuggestions(in: draft.wrappedValue, members: room.members)
        return VStack(spacing: 0) {
            header(room)
            Divider()
            transcript(room)
            VStack(alignment: .leading, spacing: 6) {
                if let error = taskChats.error {
                    Text(verbatim: error).font(.caption).foregroundStyle(.red)
                }
                if !suggestions.isEmpty {
                    mentionPicker(suggestions) { chooseMention($0, in: draft) }
                }
                composer(draft: draft, room: room, suggestions: suggestions)
            }
            .frame(maxWidth: 820, alignment: .leading)
            .padding(.horizontal, 24).padding(.top, 8).padding(.bottom, 16)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.canvas)
    }

    private func header(_ room: TaskChatRoom) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "checklist").foregroundStyle(.secondary).accessibilityHidden(true)
            Text(verbatim: room.title).font(.headline).lineLimit(1).layoutPriority(1)
            WindowHeaderSpace(minWidth: 8)
            Button { editsTask = true } label: {
                Label("Members", systemImage: "person.2")
                    .font(.callout.weight(.medium))
                    .padding(.horizontal, 11).padding(.vertical, 7)
                    .background(Theme.card, in: Capsule())
                    .overlay { Capsule().strokeBorder(Theme.hairline).allowsHitTesting(false) }
                    .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .fixedSize()
            .accessibilityValue("\(room.members.count) members")
            .help("Manage task members")
        }
        .padding(.horizontal, 16)
        .frame(height: Theme.titleBarHeight)
    }

    private func transcript(_ room: TaskChatRoom) -> some View {
        let active = taskChats.active.flatMap { $0.taskID == room.id ? $0 : nil }
        let queued = taskChats.pendingCount(for: room.id)
        let revision = TranscriptRevision(roomID: room.id, lastMessage: room.messages.last?.id,
                                          activeMember: active?.member.id, queued: queued)
        return ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    if room.messages.isEmpty {
                        VStack(spacing: 6) {
                            Text(room.members.isEmpty ? "Add task members" : "Start the conversation")
                                .font(.title3.weight(.medium))
                            if !room.members.isEmpty {
                                Text("Send to everyone or mention specific task members with @.")
                                    .font(.callout).foregroundStyle(.secondary)
                                    .multilineTextAlignment(.center)
                            }
                        }
                        .padding(.vertical, 36)
                        .frame(maxWidth: .infinity)
                    }
                    ForEach(room.messages, id: \.id) {
                        TaskChatMessageRow(message: $0, mentionRanges: room.mentionRanges(in:))
                    }
                    if let active {
                        TaskChatLiveRun(member: active.member, session: active.session,
                                        stop: { taskChats.stop(room.id) },
                                        revealApproval: { proxy.scrollTo(ScrollAnchor.end, anchor: .bottom) })
                    }
                    if queued > 0 {
                        HStack {
                            Label(queued == 1 ? "1 reply queued" : "\(queued) replies queued", systemImage: "clock")
                                .font(.caption).foregroundStyle(.secondary)
                            if active == nil {
                                Spacer()
                                Button("Cancel queued replies", role: .destructive) { taskChats.stop(room.id) }
                                    .controlSize(.small)
                            }
                        }
                    }
                    Color.clear.frame(height: 1).id(ScrollAnchor.end)
                }
                .padding(.horizontal, 24).padding(.vertical, 16)
                .frame(maxWidth: 820, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
            .task(id: revision) {
                await Task.yield()
                guard !Task.isCancelled else { return }
                proxy.scrollTo(ScrollAnchor.end, anchor: .bottom)
            }
        }
    }

    private func composer(draft: Binding<String>, room: TaskChatRoom, suggestions: [TaskChatMember]) -> some View {
        let text = draft.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let recipients = room.recipients(in: text)
        let canSend = recipients?.isEmpty == false && !text.isEmpty
        return VStack(alignment: .leading, spacing: 5) {
            Text(recipientLabel(recipients, members: room.members))
                .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                .padding(.leading, 4)
            HStack(alignment: .bottom, spacing: 8) {
                TextField("Message this task…", text: draft, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.body)
                    .lineLimit(1...6)
                    .focused($composerFocused)
                    .onSubmit { submit(draft, room: room, suggestions: suggestions) }
                    .onKeyPress(.return, phases: [.down, .repeat]) { press in
                        let modifiers = press.modifiers.intersection([.shift, .command, .control, .option])
                        let window = NSApp.currentEvent?.window ?? NSApp.keyWindow
                        guard modifiers == .shift, let editor = window?.firstResponder as? NSTextView,
                              !editor.hasMarkedText() else { return .ignored }
                        editor.insertNewlineIgnoringFieldEditor(nil)
                        return .handled
                    }
                    .onKeyPress(.upArrow) { moveMention(by: -1, in: suggestions) }
                    .onKeyPress(.downArrow) { moveMention(by: 1, in: suggestions) }
                    .onKeyPress(.escape) {
                        guard !suggestions.isEmpty else { return .ignored }
                        hidesSuggestions = true
                        highlightedMember = nil
                        return .handled
                    }
                    .padding(.vertical, 9)
                Button { submit(draft, room: room, suggestions: suggestions) } label: {
                    Image(systemName: "arrow.up").font(.system(size: 14, weight: .bold))
                        .foregroundStyle(Theme.onAccent)
                        .frame(width: 34, height: 34)
                        .background(Theme.accent, in: Circle())
                }
                .buttonStyle(.plain)
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(!canSend && suggestions.isEmpty)
                .opacity(canSend || !suggestions.isEmpty ? 1 : 0.4)
                .accessibilityLabel(suggestions.isEmpty ? "Send" : "Select agent mention")
                .help(suggestions.isEmpty ? "Send message" : "Select agent mention")
            }
            .padding(.leading, 16).padding(.trailing, 6).padding(.vertical, 6)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 24))
            .overlay { RoundedRectangle(cornerRadius: 24).strokeBorder(Theme.hairline).allowsHitTesting(false) }
        }
    }

    private func recipientLabel(_ recipients: [UUID]?, members: [TaskChatMember]) -> String {
        guard let recipients else { return "Choose a task member for each @mention." }
        guard !recipients.isEmpty else { return "Add members to send a message." }
        if recipients.count == members.count { return "To everyone" }
        let chosen = recipients.compactMap { id in members.first(where: { $0.id == id }) }
        return "To " + chosen.map { "@\($0.handle)" }.joined(separator: ", ")
    }

    private func draftBinding(for id: UUID) -> Binding<String> {
        Binding(get: { drafts[id, default: ""] }, set: { text in
            drafts[id] = text
            highlightedMember = nil
            hidesSuggestions = false
        })
    }

    private func mentionRange(in text: String) -> Range<String.Index>? {
        text.range(of: #"(?<![\p{L}\p{N}\p{M}_@./=\\])@[\p{L}\p{N}\p{M}_-]*\z"#,
                   options: .regularExpression)
    }

    private func mentionSuggestions(in text: String, members: [TaskChatMember]) -> [TaskChatMember] {
        guard composerFocused, !hidesSuggestions, let range = mentionRange(in: text) else { return [] }
        let query = String(text[range].dropFirst())
        return members.filter {
            query.isEmpty || $0.name.localizedCaseInsensitiveContains(query) || $0.handle.localizedCaseInsensitiveContains(query)
        }
    }

    private func mentionPicker(_ suggestions: [TaskChatMember],
                               choose: @escaping (TaskChatMember) -> Void) -> some View {
        let highlight = highlightedMember ?? suggestions.first?.id
        return ScrollViewReader { proxy in
            ScrollView {
                VStack(spacing: 2) {
                    ForEach(suggestions, id: \.id) { member in
                        Button { choose(member) } label: {
                            TaskChatMemberLine(name: member.name, handle: member.handle,
                                               session: model.agents.first { $0.id == member.id })
                                .padding(.horizontal, 8).padding(.vertical, 4)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(member.id == highlight ? Theme.bubble : .clear,
                                            in: RoundedRectangle(cornerRadius: 6))
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .id(member.id)
                    }
                }
                .padding(4)
            }
            .frame(height: CGFloat(min(suggestions.count, 4)) * 42 + 8)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 14))
            .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(Theme.hairline).allowsHitTesting(false) }
            .onChange(of: highlightedMember) { _, id in
                if let id { proxy.scrollTo(id) }
            }
        }
    }

    private func chooseMention(_ member: TaskChatMember, in draft: Binding<String>) {
        var text = draft.wrappedValue
        guard let range = mentionRange(in: text) else { return }
        text.replaceSubrange(range, with: "@\(member.handle) ")
        draft.wrappedValue = text
        composerFocused = true
    }

    private func moveMention(by offset: Int, in suggestions: [TaskChatMember]) -> KeyPress.Result {
        guard !suggestions.isEmpty else { return .ignored }
        let index = suggestions.firstIndex { $0.id == highlightedMember } ?? 0
        highlightedMember = suggestions[min(max(index + offset, 0), suggestions.count - 1)].id
        return .handled
    }

    private func submit(_ draft: Binding<String>, room: TaskChatRoom, suggestions: [TaskChatMember]) {
        if let member = suggestions.first(where: { $0.id == highlightedMember }) ?? suggestions.first {
            chooseMention(member, in: draft)
            return
        }
        let text = draft.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, room.recipients(in: text)?.isEmpty == false else { return }
        if taskChats.send(text, to: room.id) { draft.wrappedValue = "" }
    }
}

private struct TaskChatMessageRow: View {
    let message: TaskChatMessage
    let mentionRanges: (String) -> [Range<String.Index>]

    var body: some View {
        switch message.author {
        case .user:
            HStack {
                Spacer(minLength: 64)
                UserPromptBubble(prompt: message.text, mentionRanges: mentionRanges)
            }
        case let .bot(_, name, avatarColor, avatarImage):
            HStack(alignment: .top, spacing: 8) {
                AgentAvatar(name: name, avatarImage: avatarImage, avatarColor: avatarColor, size: 24)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 4) {
                    Text(verbatim: name).font(.callout.weight(.semibold))
                    ChatMarkdown(markdown: message.text, mentionRanges: mentionRanges)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        case .notice:
            Text(verbatim: message.text).font(.callout).foregroundStyle(.secondary)
        }
    }
}

private struct TaskChatLiveRun: View {
    let member: TaskChatMember
    @ObservedObject var session: AgentSession
    let stop: () -> Void
    let revealApproval: () -> Void

    var body: some View {
        let approvals = session.pendingActionItems
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                AgentAvatar(config: session.config, size: 22).accessibilityHidden(true)
                Text(verbatim: member.name).font(.callout.weight(.medium)).lineLimit(1)
                Spacer(minLength: 0)
                if approvals.isEmpty && !session.isStopping { ProgressView().controlSize(.mini).accessibilityHidden(true) }
                Text(session.isStopping ? "Stopping…" : approvals.isEmpty ? "Working…" : "Approval needed")
                    .font(.caption).foregroundStyle(.secondary).fixedSize()
                Button("Stop", role: .destructive, action: stop)
                    .controlSize(.small).disabled(session.isStopping)
            }
            .padding(9)
            .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 10))
            ForEach(approvals) { item in
                ChatRow(item: item).environmentObject(session)
            }
        }
        .task(id: approvals.map(\.id)) {
            guard !approvals.isEmpty else { return }
            await Task.yield()
            guard !Task.isCancelled else { return }
            revealApproval()
        }
    }
}

struct TaskChatEditor: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var taskChats: TaskChats
    @Environment(\.dismiss) private var dismiss
    let room: TaskChatRoom?
    @State private var title: String
    @State private var memberIDs: [UUID]
    @State private var showsError = false

    init(room: TaskChatRoom?) {
        self.room = room
        _title = State(initialValue: room?.title ?? "")
        _memberIDs = State(initialValue: room?.members.map(\.id) ?? [])
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(room == nil ? "New task" : "Edit task")
                .font(.headline).padding(16)
            Divider()
            Form {
                TextField("Name", text: $title)
                Section("Members") {
                    ForEach(model.agents) { session in
                        let handle = room?.members.first { $0.id == session.id }?.handle
                        Toggle(isOn: membership(session.id)) {
                            TaskChatMemberLine(name: session.config.name, handle: handle, session: session)
                        }
                        .toggleStyle(.checkbox)
                    }
                    ForEach(unavailableMembers, id: \.id) { member in
                        Toggle(isOn: membership(member.id)) {
                            TaskChatMemberLine(name: member.name, handle: member.handle, session: nil)
                        }
                        .toggleStyle(.checkbox)
                        .disabled(!memberIDs.contains(member.id))
                    }
                    Text("Task messages and replies are shared with members’ configured models and computers.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if showsError, let error = taskChats.error {
                    Text(verbatim: error).font(.caption).foregroundStyle(.red)
                }
            }
            .formStyle(.grouped)
            Divider()
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }
                Button(room == nil ? "Create" : "Save") {
                    let accepted = taskChats.save(id: room?.id, title: title, memberIDs: memberIDs)
                    if accepted { dismiss() }
                    else { showsError = true }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .padding(12)
        }
        .frame(width: 450, height: 430)
    }

    private func membership(_ id: UUID) -> Binding<Bool> {
        Binding(get: { memberIDs.contains(id) }, set: { selected in
            if selected {
                if !memberIDs.contains(id) { memberIDs.append(id) }
            } else {
                memberIDs.removeAll { $0 == id }
            }
            showsError = false
        })
    }

    private var unavailableMembers: [TaskChatMember] {
        (room?.members ?? []).filter { member in !model.agents.contains { $0.id == member.id } }
    }
}

private struct TaskChatMemberLine: View {
    @EnvironmentObject private var model: AppModel
    let name: String
    let handle: String?
    let session: AgentSession?

    var body: some View {
        let route = if let session {
            model.memoryRoute(for: session).displayName
        } else {
            "Agent unavailable"
        }
        HStack(spacing: 8) {
            if let session {
                AgentAvatar(config: session.config, size: 24).accessibilityHidden(true)
            } else {
                AgentAvatar(name: name, avatarImage: nil, avatarColor: nil, size: 24).accessibilityHidden(true)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: session?.config.name ?? name).font(.callout.weight(.medium)).lineLimit(1)
                Text(verbatim: handle.map { "@\($0) · \(route)" } ?? route)
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
    }
}

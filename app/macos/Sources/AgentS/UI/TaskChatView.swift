import AppKit
import SwiftUI
import UniformTypeIdentifiers
import AgentSCore

struct TaskChatSidebarSection: View {
    @EnvironmentObject private var taskChats: TaskChats

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            SideHeader(title: "Group Chats", symbol: "bubble.left.and.bubble.right")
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
                        if taskChats.active(for: room.id) != nil { ProgressView().controlSize(.small) }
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
    @Binding var showsComputer: Bool
    @State private var drafts: [UUID: String] = [:]
    @State private var attachmentDrafts: [UUID: ComposerAttachmentDraft] = [:]
    @State private var attachmentPickerRoom: UUID?
    @State private var showsAttachmentPicker = false
    @State private var isImageDropTargeted = false
    @State private var highlightedMember: UUID?
    @State private var hidesSuggestions = false
    @State private var editsTask = false
    @FocusState private var composerFocused: Bool

    private enum ScrollAnchor: Hashable {
        case message(UUID)
        case activity(UUID)
        case queued
        case continuation
    }

    private struct ContinuationRevision: Equatable {
        let member: TaskChatMember
        let requestedWork: String
    }

    private struct TranscriptRevision: Equatable {
        let lastMessage: UUID?
        let target: ScrollAnchor?
        let queued: Int
        let continuations: [ContinuationRevision]
    }

    var body: some View {
        Group {
            if let room = taskChats.rooms.first(where: { $0.id == taskChats.selectedID }) {
                chat(room)
                    .sheet(isPresented: $editsTask) { TaskChatEditor(room: room) }
            }
        }
        .fileImporter(isPresented: $showsAttachmentPicker, allowedContentTypes: [.image],
                      allowsMultipleSelection: true, onCompletion: attachPickedImages)
        .onChange(of: taskChats.selectedID) {
            composerFocused = false
            highlightedMember = nil
            hidesSuggestions = false
            isImageDropTargeted = false
        }
        .onChange(of: taskChats.rooms.map(\.id)) { _, rooms in
            attachmentDrafts = attachmentDrafts.filter { rooms.contains($0.key) }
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
                if let error = taskChats.sendError(for: room.id) ?? taskChats.error {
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
        .onDrop(of: [.fileURL, .image], isTargeted: $isImageDropTargeted) { acceptImageDrop($0, in: room.id) }
    }

    private func header(_ room: TaskChatRoom) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "bubble.left.and.bubble.right").foregroundStyle(.secondary).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: room.title).font(.headline).lineLimit(1)
                    .help(room.title)
                if let description = room.description, !description.isEmpty {
                    Text(verbatim: description).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                        .help(description)
                }
            }
            .layoutPriority(1)
            WindowHeaderSpace(minWidth: 8).layoutPriority(-1)
            ViewThatFits(in: .horizontal) {
                headerActions(room, compact: false)
                headerActions(room, compact: true)
            }
        }
        .padding(.horizontal, 16)
        .frame(height: Theme.titleBarHeight)
    }

    private func headerActions(_ room: TaskChatRoom, compact: Bool) -> some View {
        HStack(spacing: 8) {
            if room.computers.contains(where: { $0.location != .linuxVM }) {
                ChatApprovalMenu(enabled: Binding(
                    get: { room.autoApproveActions == true },
                    set: { taskChats.setAutoApproveActions($0, for: room.id) }
                ), askTitle: "Ask for approval", scope: "Applies to new agent runs in this group.", compact: compact)
            }
            Button { editsTask = true } label: {
                headerLabel("Edit group", symbol: "square.and.pencil", compact: compact)
            }
            .buttonStyle(.plain)
            .fixedSize()
            .accessibilityLabel("Edit group")
            .accessibilityValue("\(room.members.count) members")
            .help("Edit the group name, description, and members")
            Button { showsComputer.toggle() } label: {
                headerLabel("Computer", symbol: "display", active: showsComputer, compact: compact)
            }
            .buttonStyle(.plain)
            .fixedSize()
            .accessibilityLabel("Computer")
            .accessibilityAddTraits(showsComputer ? [.isSelected] : [])
            .help(showsComputer ? "Hide group computers" : "Show group computers")
        }
        .fixedSize()
    }

    private func headerLabel(_ title: LocalizedStringKey, symbol: String, active: Bool = false, compact: Bool) -> some View {
        Group {
            if compact { Image(systemName: symbol) }
            else { Label(title, systemImage: symbol) }
        }
        .font(.callout.weight(.medium))
        .padding(.horizontal, 11).padding(.vertical, 7)
        .background(active ? Theme.bubble.opacity(2) : Theme.card, in: Capsule())
        .overlay { Capsule().strokeBorder(Theme.hairline).allowsHitTesting(false) }
        .contentShape(Capsule())
    }

    private func transcript(_ room: TaskChatRoom) -> some View {
        let active = taskChats.active(for: room.id)
        let queued = taskChats.pendingCount(for: room.id)
        let continuations = room.continuationOffers
        let target: ScrollAnchor?
        if !continuations.isEmpty {
            target = .continuation
        } else if queued > 0 {
            target = .queued
        } else if let active {
            target = .activity(active.session.id)
        } else {
            target = room.messages.last.map { .message($0.id) }
        }
        let revision = TranscriptRevision(lastMessage: room.messages.last?.id, target: target, queued: queued,
                                          continuations: continuations.map {
                                              ContinuationRevision(member: $0.member, requestedWork: $0.requestedWork)
                                          })
        return ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    if room.messages.isEmpty {
                        VStack(spacing: 6) {
                            Text(room.members.isEmpty ? "Add group members" : "Start the conversation")
                                .font(.title3.weight(.medium))
                            if !room.members.isEmpty {
                                Text("Send to everyone or mention specific members with @.")
                                    .font(.callout).foregroundStyle(.secondary)
                                    .multilineTextAlignment(.center)
                            }
                        }
                        .padding(.vertical, 36)
                        .frame(maxWidth: .infinity)
                    }
                    ForEach(room.messages, id: \.id) {
                        TaskChatMessageRow(message: $0, mentionRanges: room.mentionRanges(in:))
                            .id(ScrollAnchor.message($0.id))
                    }
                    if let active {
                        TaskChatLiveRun(member: active.member, session: active.session,
                                        stop: { taskChats.stop(room.id) },
                                        revealApproval: { proxy.scrollTo(ScrollAnchor.activity(active.session.id), anchor: .bottom) },
                                        revealActivity: { proxy.scrollTo(ScrollAnchor.activity(active.session.id), anchor: .top) })
                            .id(ScrollAnchor.activity(active.session.id))
                    }
                    if queued > 0 {
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Label(queued == 1 ? "1 reply queued" : "\(queued) replies queued", systemImage: "clock")
                                    .font(.caption).foregroundStyle(.secondary)
                                if active == nil {
                                    Spacer()
                                    Button("Cancel queued replies", role: .destructive) { taskChats.stop(room.id) }
                                        .controlSize(.small)
                                }
                            }
                            if active == nil, let reason = taskChats.waitingReason(for: room.id) {
                                Text(verbatim: reason)
                                    .font(.caption).foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .id(ScrollAnchor.queued)
                    }
                    if !continuations.isEmpty {
                        TaskContinuationCard(roomID: room.id, offers: continuations)
                            .id(ScrollAnchor.continuation)
                    }
                }
                .padding(.horizontal, 24).padding(.vertical, 16)
                .frame(maxWidth: 820, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
            .task(id: revision) {
                await Task.yield()
                guard !Task.isCancelled, let target else { return }
                // A real row can be measured when the heights of earlier Markdown rows are still estimated.
                proxy.scrollTo(target, anchor: target == .continuation ? .top : .bottom)
            }
        }
        .id(room.id)
    }

    private func composer(draft: Binding<String>, room: TaskChatRoom, suggestions: [TaskChatMember]) -> some View {
        let text = draft.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let attachments = attachmentDrafts[room.id] ?? ComposerAttachmentDraft()
        let hasImages = !attachments.files.isEmpty
        let recipients = room.recipients(in: text, hasAttachments: hasImages)
        let importing = attachments.pendingDrops > 0
        let dropTarget = isImageDropTargeted && !importing
        let canSend = !importing && recipients?.isEmpty == false && (!text.isEmpty || hasImages)
        let actionEnabled = canSend || !suggestions.isEmpty
        return VStack(alignment: .leading, spacing: 5) {
            Text(recipientLabel(recipients, members: room.members))
                .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                .padding(.leading, 4)
            VStack(alignment: .leading, spacing: 4) {
                attachmentDetails(attachments, in: room.id)
                HStack(alignment: .top, spacing: 8) {
                    attachmentButton(for: room.id)
                        .disabled(importing)
                    HStack(alignment: .bottom, spacing: 8) {
                        TextField("Message the group…", text: draft, axis: .vertical)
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
                            .background(ComposerPasteShortcut(isEnabled: composerFocused) { pasteImages(in: room.id) })
                            .padding(.vertical, 9)
                        Button { submit(draft, room: room, suggestions: suggestions) } label: {
                            Image(systemName: "arrow.up").font(.system(size: 14, weight: .bold))
                                .foregroundStyle(Theme.onAccent)
                                .frame(width: 34, height: 34)
                                .background(Theme.accent, in: Circle())
                        }
                        .buttonStyle(.plain)
                        .modifier(ChatButtonHover(tint: Theme.onAccent.opacity(0.15)))
                        .keyboardShortcut(.return, modifiers: .command)
                        .disabled(!actionEnabled)
                        .opacity(actionEnabled ? 1 : 0.4)
                        .accessibilityLabel(suggestions.isEmpty ? "Send" : "Select agent mention")
                        .help(suggestions.isEmpty ? "Send message" : "Select agent mention")
                    }
                }
                .padding(.leading, 8).padding(.trailing, 6)
            }
            .padding(.vertical, 6)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 24))
            .overlay {
                RoundedRectangle(cornerRadius: 24)
                    .strokeBorder(dropTarget ? Theme.accent : Theme.hairline, lineWidth: dropTarget ? 2 : 1)
                    .allowsHitTesting(false)
            }
        }
    }

    private func attachmentButton(for roomID: UUID) -> some View {
        Button {
            attachmentPickerRoom = roomID
            showsAttachmentPicker = true
        } label: {
            Image(systemName: "plus")
                .font(.system(size: 15, weight: .medium))
                .foregroundStyle(.secondary)
                .frame(width: 30, height: 34)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .modifier(ChatButtonHover())
        .accessibilityLabel("Attach images")
        .help("Attach images")
    }

    @ViewBuilder private func attachmentDetails(_ attachments: ComposerAttachmentDraft, in roomID: UUID) -> some View {
        if !attachments.files.isEmpty {
            ScrollView(.horizontal) {
                HStack(spacing: 6) {
                    ForEach(attachments.files) { file in
                        ChatAttachmentChip(name: file.url.lastPathComponent) {
                            attachmentDrafts[roomID]?.files.removeAll { $0.id == file.id }
                            attachmentDrafts[roomID]?.error = nil
                            composerFocused = true
                        }
                    }
                }
                .padding(.horizontal, 12)
            }
            .scrollIndicators(.hidden)
            .padding(.top, 4)
        }
        if attachments.pendingDrops > 0 {
            HStack(spacing: 6) {
                ProgressView().controlSize(.mini).accessibilityHidden(true)
                Text("Attaching images…").font(.caption).foregroundStyle(.secondary)
            }
            .padding(.horizontal, 14)
        } else if let error = attachments.error {
            Text(verbatim: error).font(.caption).foregroundStyle(.red)
                .padding(.horizontal, 14)
        }
    }

    private func attachPickedImages(_ result: Result<[URL], Error>) {
        guard let roomID = attachmentPickerRoom else { return }
        attachmentPickerRoom = nil
        guard taskChats.rooms.contains(where: { $0.id == roomID }) else { return }
        var draft = attachmentDrafts[roomID] ?? ComposerAttachmentDraft()
        switch result {
        case let .success(urls):
            let images = urls.filter(\.isFileURL).map { ComposerFile(url: $0) }.filter(\.isImage)
            draft.error = images.count == urls.count ? nil : "Choose image files to attach."
            for image in images { draft.append(image) }
        case let .failure(error):
            draft.error = "Couldn’t attach images. \(error.localizedDescription)"
        }
        attachmentDrafts[roomID] = draft
        if taskChats.selectedID == roomID { composerFocused = true }
    }

    private func pasteImages(in roomID: UUID) -> Bool {
        guard taskChats.selectedID == roomID else { return false }
        var draft = attachmentDrafts[roomID] ?? ComposerAttachmentDraft()
        guard draft.appendClipboardImages() else { return false }
        attachmentDrafts[roomID] = draft
        return true
    }

    private func acceptImageDrop(_ providers: [NSItemProvider], in roomID: UUID) -> Bool {
        guard taskChats.selectedID == roomID, attachmentDrafts[roomID]?.pendingDrops ?? 0 == 0 else { return false }
        let images = providers.filter(ComposerFile.accepts)
        guard !images.isEmpty else { return false }
        attachmentDrafts[roomID, default: ComposerAttachmentDraft()].pendingDrops = images.count
        attachmentDrafts[roomID]?.error = nil
        for provider in images {
            ComposerFile.load(from: provider) { file in
                Task { @MainActor in finishImageDrop(file, in: roomID) }
            }
        }
        return true
    }

    private func finishImageDrop(_ file: ComposerFile?, in roomID: UUID) {
        guard var draft = attachmentDrafts[roomID], draft.pendingDrops > 0,
              taskChats.rooms.contains(where: { $0.id == roomID }) else { return }
        if let file, file.isImage { draft.append(file) }
        else { draft.error = "Couldn’t attach one or more dropped images." }
        draft.pendingDrops -= 1
        attachmentDrafts[roomID] = draft
        if draft.pendingDrops == 0, taskChats.selectedID == roomID { composerFocused = true }
    }

    private func recipientLabel(_ recipients: [UUID]?, members: [TaskChatMember]) -> String {
        guard let recipients else { return "Choose a group member for each @mention." }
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
        let attachments = attachmentDrafts[room.id] ?? ComposerAttachmentDraft()
        let hasImages = !attachments.files.isEmpty
        guard attachments.pendingDrops == 0, !text.isEmpty || hasImages,
              room.recipients(in: text, hasAttachments: hasImages)?.isEmpty == false else { return }
        if taskChats.send(text, to: room.id, attachmentURLs: attachments.files.map(\.url)) {
            draft.wrappedValue = ""
            attachmentDrafts[room.id] = nil
        }
    }
}

private struct TaskContinuationCard: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var taskChats: TaskChats
    let roomID: UUID
    let offers: [TaskContinuationOffer]

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Continue paused replies?", systemImage: "pause.circle")
                .font(.callout.weight(.semibold))
                .accessibilityAddTraits(.isHeader)
            ForEach(offers, id: \.id) { offer in
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        avatar(for: offer.member).accessibilityHidden(true)
                        Text(verbatim: offer.member.name).font(.callout.weight(.medium))
                    }
                    Text(verbatim: offer.requestedWork)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(8)
                        .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 8))
                }
            }
            HStack(spacing: 8) {
                Spacer(minLength: 0)
                Button("Dismiss", role: .cancel) { taskChats.dismissPausedReplies(in: roomID) }
                    .buttonStyle(.bordered)
                    .accessibilityLabel("Dismiss paused replies")
                Button("Continue") { _ = taskChats.continuePausedReplies(in: roomID) }
                    .buttonStyle(.borderedProminent).tint(Theme.accent)
                    .accessibilityLabel("Continue paused replies")
            }
            .controlSize(.small)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.hairline).allowsHitTesting(false) }
        .accessibilityElement(children: .contain)
    }

    private func avatar(for member: TaskChatMember) -> AgentAvatar {
        if let agent = model.agents.first(where: { $0.id == member.id }) {
            return AgentAvatar(config: agent.config, size: 20)
        }
        return AgentAvatar(name: member.name, avatarImage: nil, avatarColor: nil, size: 20)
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
                VStack(alignment: .trailing, spacing: 4) {
                    let attachments = message.attachmentNames ?? []
                    if !message.text.isEmpty || attachments.isEmpty {
                        UserPromptBubble(prompt: message.text, mentionRanges: mentionRanges)
                    }
                    ForEach(Array(attachments.enumerated()), id: \.offset) { _, name in
                        ChatAttachmentChip(name: name).fixedSize(horizontal: true, vertical: false)
                    }
                }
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
    let revealActivity: () -> Void
    @State private var showsActivity = false
    @State private var expandedStepID: String?

    var body: some View {
        let approvals = session.pendingActionItems
        let steps = session.items.filter { item in
            if case .step = item.kind { return true }
            return false
        }
        let status = statusTitle(steps: steps, needsApproval: !approvals.isEmpty)
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Button { showsActivity.toggle() } label: {
                    HStack(spacing: 8) {
                        AgentAvatar(config: session.config, size: 22).accessibilityHidden(true)
                        Text(verbatim: member.name).font(.callout.weight(.medium)).lineLimit(1)
                            .frame(maxWidth: 92, alignment: .leading)
                            .help(member.name)
                        HStack(spacing: 6) {
                            Group {
                                if approvals.isEmpty && !session.isStopping { ProgressView().controlSize(.mini) }
                                else { Color.clear }
                            }
                            .frame(width: 14, height: 16)
                            .accessibilityHidden(true)
                            Text(verbatim: status).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                                .help(status)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        Image(systemName: showsActivity ? "chevron.down" : "chevron.right")
                            .font(.caption2.weight(.semibold)).foregroundStyle(.secondary)
                            .frame(width: 12)
                            .opacity(steps.isEmpty ? 0 : 1)
                            .accessibilityHidden(true)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(steps.isEmpty)
                .accessibilityLabel("\(member.name), \(status)")
                .accessibilityHint(showsActivity ? "Hide action history" : "Show action history")
                Button("Stop", role: .destructive, action: stop)
                    .controlSize(.small).fixedSize().disabled(session.isStopping)
            }
            .padding(9)
            .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 10))
            if showsActivity {
                ChatActivitySteps(steps: steps[...], isCurrentTurnRunning: session.isRunning,
                                  expandedStepSelection: $expandedStepID)
                    .background(Theme.card, in: RoundedRectangle(cornerRadius: 10))
                    .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(Theme.hairline).allowsHitTesting(false) }
            }
            ForEach(approvals) { item in
                ChatRow(item: item).environmentObject(session)
            }
        }
        .task(id: showsActivity) {
            guard showsActivity else { return }
            await Task.yield()
            guard !Task.isCancelled else { return }
            revealActivity()
        }
        .task(id: approvals.map(\.id)) {
            guard !approvals.isEmpty else { return }
            await Task.yield()
            guard !Task.isCancelled else { return }
            revealApproval()
        }
    }

    private func statusTitle(steps: [ChatItem], needsApproval: Bool) -> String {
        if session.isStopping { return "Stopping…" }
        if needsApproval { return "Approval needed" }
        // Task turns have a fresh session. Prefer a step still running when tools overlap.
        let running = steps.last { item in
            if case .step(_, false, false, _) = item.kind { return true }
            return false
        }
        return (running ?? steps.last)?.activityStepTitle ?? "Working…"
    }
}

struct TaskChatEditor: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var taskChats: TaskChats
    @Environment(\.dismiss) private var dismiss
    let room: TaskChatRoom?
    @State private var title: String
    @State private var groupDescription: String
    @State private var memberIDs: [UUID]
    @State private var showsError = false

    init(room: TaskChatRoom?) {
        self.room = room
        _title = State(initialValue: room?.title ?? "")
        _groupDescription = State(initialValue: room?.description ?? "")
        _memberIDs = State(initialValue: room?.members.map(\.id) ?? [])
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(room == nil ? "New group chat" : "Edit group chat")
                .font(.headline).padding(16)
            Divider()
            Form {
                TextField("Name", text: $title)
                TextField("Description", text: $groupDescription, prompt: Text("Optional"), axis: .vertical)
                    .lineLimit(3...6)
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
                    Text("Group messages and replies are shared with members’ configured models and computers.")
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
                    let accepted = taskChats.save(id: room?.id, title: title, memberIDs: memberIDs,
                                                   description: groupDescription)
                    if accepted { dismiss() }
                    else { showsError = true }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .padding(12)
        }
        .frame(width: 450, height: 500)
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

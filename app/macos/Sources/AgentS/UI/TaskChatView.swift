import AppKit
import SwiftUI
import UniformTypeIdentifiers
import AgentSCore

struct TaskChatSidebarSection: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var taskChats: TaskChats
    @State private var editing: TaskChatEditSheet?
    @State private var roomToDelete: TaskChatRoom?
    @State private var deletionError: String?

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
                            HStack(spacing: 4) {
                                Text(room.members.count == 1 ? "1 member" : "\(room.members.count) members")
                                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                                ForEach(computerPlatforms(for: room), id: \.self) { platform in
                                    AgentComputerBadge(platform: platform)
                                }
                            }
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
                .contextMenu {
                    Button("Rename", systemImage: "pencil") { editing = .rename(room) }
                    Button("Manage members", systemImage: "person.2") { editing = .members(room) }
                    Divider()
                    Button(role: .destructive) { roomToDelete = room } label: {
                        Label("Delete group chat", systemImage: "trash")
                    }
                }
            }
        }
        .sheet(item: $editing) { $0.content }
        .alert("Delete group chat?", isPresented: Binding(
            get: { roomToDelete != nil }, set: { if !$0 { roomToDelete = nil } }
        ), presenting: roomToDelete) { room in
            Button("Delete", role: .destructive) {
                if !taskChats.deleteRoom(room.id) {
                    deletionError = taskChats.error ?? "The group chat could not be deleted."
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: { room in
            Text("“\(room.title)” and its task history will be permanently deleted. Any replies in progress will stop.")
        }
        .alert("Couldn’t delete group chat", isPresented: Binding(
            get: { deletionError != nil }, set: { if !$0 { deletionError = nil } }
        )) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(deletionError ?? "")
        }
    }

    private func computerPlatforms(for room: TaskChatRoom) -> [AgentComputerPlatform] {
        var seen: Set<AgentComputerPlatform> = []
        return room.members.compactMap { member in
            guard let session = model.agents.first(where: { $0.id == member.id }) else { return nil }
            let platform = model.computerPlatform(for: session.config)
            return seen.insert(platform).inserted ? platform : nil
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
    let sidebarControls: ChatSidebarControls
    let showsSidebar: Bool
    @Binding var selectedTask: UUID?
    @Binding var sourceMessage: UUID?
    @Binding var newTask: TaskChatMessage?
    let showTasks: () -> Void
    @State private var attachmentDrafts: [UUID: ComposerAttachmentDraft] = [:]
    @State private var attachmentPickerRoom: UUID?
    @State private var showsAttachmentPicker = false
    @State private var isFileDropTargeted = false
    /// The message each group chat's composer is replying to.
    @State private var replyTargets: [UUID: UUID] = [:]
    @State private var editing: TaskChatEditSheet?
    @State private var isTitleHovered = false
    @State private var sendRevision = 0
    @State private var createdTask: UUID?

    @FocusState private var composerFocused: Bool

    fileprivate enum ScrollAnchor: Hashable {
        case message(UUID)
        case activity(UUID)
        case approval(String)
        case continuation
    }

    private struct ContinuationRevision: Equatable {
        let member: TaskChatMember
        let requestedWork: String
    }

    private enum TranscriptRow: Identifiable {
        case message(TaskChatMessage)
        case activity(TaskChatRun)

        var id: ScrollAnchor {
            switch self {
            case let .message(message): .message(message.id)
            case let .activity(run): .activity(run.session.id)
            }
        }

        @MainActor var order: Int {
            switch self {
            case let .message(message): message.orderInTranscript
            case let .activity(run): run.transcriptOrder
            }
        }
    }

    var body: some View {
        Group {
            if let room = taskChats.rooms.first(where: { $0.id == taskChats.selectedID }) {
                chat(room)
            }
        }
        .sheet(item: $editing) { $0.content }
        .sheet(item: $newTask, onDismiss: {
            if let createdTask {
                openTask(createdTask)
                self.createdTask = nil
            }
        }) { message in
            if let room = taskChats.rooms.first(where: { $0.id == taskChats.selectedID }) {
                let requestID = (room.taskIndex ?? GroupChatTaskIndex()).requestID(for: message)
                let request = room.messages.first(where: { $0.id == requestID }) ?? message
                GroupChatTaskTitleSheet(title: "Create task", value: TaskChatReply.preview(of: request, limit: 100), showsGroupError: true) { title in
                    guard let taskID = taskChats.createTask(from: message, title: title, in: room.id) else { return false }
                    createdTask = taskID
                    return true
                }
            }
        }
        .fileImporter(isPresented: $showsAttachmentPicker, allowedContentTypes: [.item],
                      allowsMultipleSelection: true, onCompletion: attachPickedFiles)
        .onChange(of: taskChats.selectedID) {
            composerFocused = false
            isFileDropTargeted = false
            isTitleHovered = false
            createdTask = nil
        }
        .onChange(of: taskChats.rooms.map(\.id)) { _, rooms in
            attachmentDrafts = attachmentDrafts.filter { rooms.contains($0.key) }
            replyTargets = replyTargets.filter { rooms.contains($0.key) }
        }
    }

    private func chat(_ room: TaskChatRoom) -> some View {
        VStack(spacing: 0) {
            header(room)
            Divider()
            VStack(spacing: 0) {
                transcript(room)
                TaskChatComposer(room: room, draft: taskChats.draft(for: room.id), target: replyTarget(in: room),
                                 replyTo: $replyTargets[room.id], attachments: $attachmentDrafts[room.id],
                                 isFileDropTargeted: isFileDropTargeted, composerFocused: $composerFocused,
                                 pickAttachments: {
                                     attachmentPickerRoom = room.id
                                     showsAttachmentPicker = true
                                 }, pasteImages: { pasteImages(in: room.id) }, didSend: { sendRevision += 1 })
                    .id(room.id)
            }
            .onDrop(of: [.fileURL, .image], isTargeted: $isFileDropTargeted) { acceptFileDrop($0, in: room.id) }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.canvas)
        .modifier(GroupSubscriptionLimits(memberIDs: room.members.map(\.id)))
    }

    private func openTask(_ id: UUID) {
        selectedTask = id
        showTasks()
    }

    private func header(_ room: TaskChatRoom) -> some View {
        let memberCount = room.members.count
        let memberSummary = memberCount == 1 ? "1 member" : "\(memberCount) members"
        return HStack(spacing: 8) {
            Image(systemName: "bubble.left.and.bubble.right")
                .frame(width: 30, height: 30)
                .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 8))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Button { editing = .rename(room) } label: {
                    HStack(spacing: 6) {
                        Text(verbatim: room.title).font(.headline).lineLimit(1)
                        Image(systemName: "pencil")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .fixedSize()
                            .opacity(isTitleHovered ? 1 : 0)
                            .accessibilityHidden(true)
                    }
                    .padding(.horizontal, 6).padding(.vertical, 3)
                    .background(Color.primary.opacity(isTitleHovered ? 0.08 : 0), in: RoundedRectangle(cornerRadius: 6))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .onHover { isTitleHovered = $0 }
                .accessibilityLabel("Rename group chat \(room.title)")
                .help("Rename \(room.title)")
                HStack(spacing: 5) {
                    Text(memberSummary).fixedSize()
                    if let description = room.description, !description.isEmpty {
                        Text("·").accessibilityHidden(true)
                        Text(verbatim: description).lineLimit(1).help(description)
                    }
                }
                .font(.caption).foregroundStyle(.secondary)
                .padding(.horizontal, 6)
            }
            .layoutPriority(1)
            WindowHeaderSpace(minWidth: 8).layoutPriority(-1)
            ViewThatFits(in: .horizontal) {
                headerActions(room, compact: false)
                headerActions(room, compact: true)
            }
            if !showsSidebar { sidebarControls }
        }
        .padding(.horizontal, 16)
        .frame(height: Theme.titleBarHeight)
    }

    private func headerActions(_ room: TaskChatRoom, compact: Bool) -> some View {
        let memberCount = room.members.count
        let selection = room.approvalSelection
        let scope = selection == nil ? "Sandbox runs start automatically. Other computers ask for approval."
            : "Applies to new agent runs in this group."
        return HStack(spacing: 8) {
            ChatApprovalMenu(selection: selection, scope: scope, compact: compact) {
                taskChats.setAutoApproveActions($0, for: room.id)
            }
            Button { editing = .members(room) } label: {
                headerControl("person.2")
            }
            .buttonStyle(.plain)
            .modifier(ChatButtonHover())
            .fixedSize()
            .accessibilityLabel("Group members")
            .accessibilityValue(memberCount == 1 ? "1 member" : "\(memberCount) members")
            .help("Manage group members")
            Button { editing = .assignmentMemory(room.id) } label: {
                headerControl("brain")
            }
            .buttonStyle(.plain)
            .modifier(ChatButtonHover())
            .fixedSize()
            .accessibilityLabel("Assignment memory")
            .help("Review assignment memory")

        }
        .fixedSize()
    }

    private func headerControl(_ symbol: String, active: Bool = false) -> some View {
        Image(systemName: symbol)
            .font(.callout.weight(.medium))
            .padding(.horizontal, 11).padding(.vertical, 7)
            .background(active ? Theme.bubble.opacity(2) : Theme.card, in: Capsule())
            .overlay { Capsule().strokeBorder(Theme.hairline).allowsHitTesting(false) }
            .contentShape(Capsule())
    }

    private func contextualQuotes(for rows: [TranscriptRow],
                                  messagesByID: [UUID: TaskChatMessage]) -> [ScrollAnchor: TaskChatMessage] {
        var latestUserMessageID: UUID?
        var quotes: [ScrollAnchor: TaskChatMessage] = [:]
        for row in rows {
            let originalID: UUID?
            switch row {
            case let .message(message):
                if message.author == .user { latestUserMessageID = message.id }
                if let explicitID = message.replyToMessageID {
                    quotes[row.id] = messagesByID[explicitID]
                    continue
                }
                originalID = message.originalUserMessageID
            case let .activity(run):
                originalID = run.originalUserMessageID
            }
            // Consecutive replies already have the request in view. Quote older requests for context.
            if let originalID, originalID != latestUserMessageID {
                quotes[row.id] = messagesByID[originalID]
            }
        }
        return quotes
    }

    private func transcript(_ room: TaskChatRoom) -> some View {
        let messagesByID = Dictionary(room.messages.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        let activeRuns = taskChats.activeRuns(for: room.id)
        let rows = (room.messages.map(TranscriptRow.message) + activeRuns.map(TranscriptRow.activity))
            .sorted { $0.order < $1.order }
        let editableEmailDraftID = rows.last { row in
            guard case let .message(message) = row, message.agentAuthorID != nil,
                  message.wasStopped != true else { return false }
            return ChatEmailDraft(reply: message.text) != nil
        }?.id
        let quotes = contextualQuotes(for: rows, messagesByID: messagesByID)
        let busyOffers = taskChats.busyOffers(in: room.id)
        let steeringStatuses = taskChats.steeringStatuses(in: room.id)
        let queue = taskChats.replyQueue(in: room.id, excluding: Set(busyOffers.map(\.id)))
        let showsQueue = queue.count > 0
        let continuations = room.continuationOffers
        let continuationRevision = continuations.map {
            ContinuationRevision(member: $0.member, requestedWork: $0.requestedWork)
        }
        return TaskChatTranscriptScroll(sendRevision: sendRevision, canFollow: sourceMessage == nil && continuations.isEmpty) {
            proxy, pauseFollowing in
            let revealOriginal: (UUID) -> Void = {
                pauseFollowing()
                proxy.scrollTo(ScrollAnchor.message($0), anchor: .center)
            }
            LazyVStack(alignment: .leading, spacing: 12) {
                if room.messages.isEmpty {
                    VStack(spacing: 6) {
                        Text(room.members.isEmpty ? "Add group members" : "Start the conversation")
                            .font(.title3.weight(.medium))
                        if !room.members.isEmpty {
                            Text("An agent will reply. Use @ to choose who responds.")
                                .font(.callout).foregroundStyle(.secondary)
                                .multilineTextAlignment(.center)
                        }
                    }
                    .padding(.vertical, 36)
                    .frame(maxWidth: .infinity)
                }
                ForEach(rows) { row in
                    switch row {
                    case let .message(message):
                        let request = message.author == .user ? message
                            : message.requestMessageID.flatMap { messagesByID[$0] }
                        let example = request.flatMap(TaskChatResponder.assignmentExample)
                        TaskChatMessageRow(message: message, mentionFormatting: room.mentionFormatting,
                                           quote: quotes[row.id],
                                           revealOriginal: revealOriginal,
                                           attachmentURL: { taskChats.savedAttachment(for: message, at: $0, in: room.id) },
                                           taskActions: ChatTaskMessageMenu(index: room.taskIndex ?? GroupChatTaskIndex(), message: message,
                                               moveToTask: { taskChats.moveToTask($0, message: $1, in: room.id) },
                                               createTask: { newTask = message }, openTask: openTask),
                                           reply: {
                                               replyTargets[room.id] = message.id
                                               composerFocused = true
                                           },
                                           rememberAssignment: example == nil || room.members.count < 2 ? nil : {
                                               if let request {
                                                   editing = .assignmentCorrection(room.id, request.id)
                                               }
                                           },
                                           isEmailDraftEditable: row.id == editableEmailDraftID)
                            .id(row.id)
                    case let .activity(active):
                        TaskChatLiveRun(name: active.displayName, session: active.session,
                                        mentionFormatting: room.mentionFormatting,
                                        quote: quotes[row.id],
                                        revealOriginal: revealOriginal,
                                        stop: { taskChats.stopRun(active.session) },
                                        revealApproval: {
                                            pauseFollowing()
                                            proxy.scrollTo(ScrollAnchor.approval($0), anchor: .top)
                                        },
                                        revealActivity: {
                                            pauseFollowing()
                                            proxy.scrollTo(row.id, anchor: .top)
                                        })
                            .id(row.id)
                    }
                }
                if showsQueue {
                    TaskChatQueuedStatus(queue: queue) { taskChats.cancelPending(in: room.id) }
                }
                ForEach(busyOffers) { offer in
                    TaskChatBusyCard(offer: offer, session: offer.run.session) { choice in
                        taskChats.resolveBusyOffer(offer.id, for: offer.run.session.id, choice: choice)
                    }
                }
                ForEach(steeringStatuses) { status in
                    steeringCard(status)
                }
                if !continuations.isEmpty {
                    TaskContinuationCard(roomID: room.id, offers: continuations)
                        .id(ScrollAnchor.continuation)
                }
            }
            .padding(.horizontal, 24).padding(.vertical, 16)
            .frame(maxWidth: 820, alignment: .leading)
            .frame(maxWidth: .infinity)
            .task(id: continuationRevision) {
                guard !continuationRevision.isEmpty, sourceMessage == nil else { return }
                await Task.yield()
                guard !Task.isCancelled else { return }
                proxy.scrollTo(ScrollAnchor.continuation, anchor: .top)
            }
            .onChange(of: sourceMessage) {
                guard let sourceMessage else { return }
                revealOriginal(sourceMessage)
                self.sourceMessage = nil
            }
        }
        .environment(\.requestEmailSend) { draftID, draft in
            taskChats.requestEmailSend(draft, in: room.id, replyingTo: draftID)
        }
        .id(room.id)
    }

    private func steeringCard(_ status: TaskChatSteeringStatus) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(verbatim: status.needsReview ? "Couldn’t confirm steering for \(status.memberName)"
                 : "Steering \(status.memberName)’s current work…")
                .font(.callout.weight(.medium))
            Text(verbatim: status.text)
                .font(.caption).foregroundStyle(.secondary).lineLimit(2)
            if status.needsReview {
                Text("The agent may have received this message. Check its reply before sending it again.")
                    .font(.caption).foregroundStyle(.secondary)
                HStack {
                    Button("Send as new turn") { taskChats.retryUnconfirmedSteering(status.id) }
                    Button("Dismiss") { taskChats.dismissUnconfirmedSteering(status.id) }
                }
                .controlSize(.small)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 10))
    }

    private func attachPickedFiles(_ result: Result<[URL], Error>) {
        guard let roomID = attachmentPickerRoom else { return }
        attachmentPickerRoom = nil
        guard taskChats.rooms.contains(where: { $0.id == roomID }) else { return }
        var draft = attachmentDrafts[roomID] ?? ComposerAttachmentDraft()
        switch result {
        case let .success(urls):
            draft.error = nil
            for url in urls where url.isFileURL { draft.append(ComposerFile(url: url)) }
        case let .failure(error):
            draft.error = "Couldn’t attach files. \(error.localizedDescription)"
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

    private func acceptFileDrop(_ providers: [NSItemProvider], in roomID: UUID) -> Bool {
        guard taskChats.selectedID == roomID, attachmentDrafts[roomID]?.pendingDrops ?? 0 == 0 else { return false }
        let files = providers.filter(ComposerFile.accepts)
        guard !files.isEmpty else { return false }
        attachmentDrafts[roomID, default: ComposerAttachmentDraft()].pendingDrops = files.count
        attachmentDrafts[roomID]?.error = nil
        for provider in files {
            ComposerFile.load(from: provider) { file in
                Task { @MainActor in finishFileDrop(file, in: roomID) }
            }
        }
        return true
    }

    private func finishFileDrop(_ file: ComposerFile?, in roomID: UUID) {
        guard var draft = attachmentDrafts[roomID], draft.pendingDrops > 0,
              taskChats.rooms.contains(where: { $0.id == roomID }) else { return }
        if let file { draft.append(file) }
        else { draft.error = "Couldn’t attach one or more dropped files." }
        draft.pendingDrops -= 1
        attachmentDrafts[roomID] = draft
        if draft.pendingDrops == 0, taskChats.selectedID == roomID { composerFocused = true }
    }

    private func replyTarget(in room: TaskChatRoom) -> TaskChatMessage? {
        guard let id = replyTargets[room.id] else { return nil }
        return room.messages.first { $0.id == id }
    }
}

private struct TaskChatComposer: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var taskChats: TaskChats
    let room: TaskChatRoom
    let draft: TaskChatDraft
    let target: TaskChatMessage?
    @Binding var replyTo: UUID?
    @Binding var attachments: ComposerAttachmentDraft?
    let isFileDropTargeted: Bool
    @FocusState.Binding var composerFocused: Bool
    let pickAttachments: () -> Void
    let pasteImages: () -> Bool
    let didSend: () -> Void
    @State private var highlightedMember: UUID?
    @State private var hidesSuggestions = false

    var body: some View {
        // Only the composer observes draft text. Transcript updates follow actual chat changes.
        let text = Binding(get: { draft.text }, set: {
            draft.text = $0
            highlightedMember = nil
            hidesSuggestions = false
        })
        let suggestions = target?.agentAuthorID == nil ? mentionSuggestions(in: draft.text, members: room.members) : []
        let action = composerAction(in: draft.text, suggestions: suggestions)
        let selectedMember = if case let .completeMention(id) = action { id } else { nil as UUID? }
        return VStack(alignment: .leading, spacing: 6) {
            if let error = taskChats.sendError(for: room.id) ?? taskChats.error {
                Text(verbatim: error).font(.caption).foregroundStyle(.red)
            }
            if !suggestions.isEmpty {
                mentionPicker(suggestions, selectedMember: selectedMember) { chooseMention($0, in: text) }
            }
            composer(text: text, suggestions: suggestions, action: action, selectedMember: selectedMember)
        }
        .frame(maxWidth: 820, alignment: .leading)
        .padding(.horizontal, 24).padding(.top, 8).padding(.bottom, 16)
    }

    private func composer(text: Binding<String>, suggestions: [TaskChatMember],
                          action: TaskChatRouting.ComposerAction, selectedMember: UUID?) -> some View {
        let draftText = text.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let attachmentDraft = attachments ?? ComposerAttachmentDraft()
        let hasAttachments = !attachmentDraft.files.isEmpty
        let recipients = room.addressedRecipients(in: draftText, hasAttachments: hasAttachments, replyingTo: target)
        let recipientSummary = if target?.agentAuthorID != nil && recipients == nil {
            "The agent you’re replying to is no longer in this group."
        } else {
            recipientLabel(recipients, members: room.members)
        }
        let importing = attachmentDraft.pendingDrops > 0
        let dropTarget = isFileDropTargeted && !importing
        let actionEnabled = action != .none
        let actionLabel = if case .completeMention = action { "Select agent mention" } else { "Send message" }
        return VStack(alignment: .leading, spacing: 5) {
            if let recipientSummary {
                Text(recipientSummary)
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    .padding(.leading, 4)
            }
            VStack(alignment: .leading, spacing: 4) {
                if let target {
                    replyBanner(target)
                }
                attachmentDetails(attachmentDraft)
                HStack(alignment: .top, spacing: 8) {
                    attachmentButton
                        .disabled(importing)
                    HStack(alignment: .bottom, spacing: 8) {
                        TextField(target?.agentAuthorID == nil ? "Message the group…" : "Write a reply…",
                                  text: text, axis: .vertical)
                            .textFieldStyle(.plain)
                            .font(.body)
                            .lineLimit(1...6)
                            .focused($composerFocused)
                            .onSubmit { submit(text, suggestions: suggestions) }
                            .onKeyPress(.return, phases: [.down, .repeat]) { press in
                                let modifiers = press.modifiers.intersection([.shift, .command, .control, .option])
                                let window = NSApp.currentEvent?.window ?? NSApp.keyWindow
                                guard modifiers == .shift, let editor = window?.firstResponder as? NSTextView,
                                      !editor.hasMarkedText() else { return .ignored }
                                editor.insertNewlineIgnoringFieldEditor(nil)
                                return .handled
                            }
                            .onKeyPress(.upArrow) { moveMention(by: -1, in: suggestions, from: selectedMember) }
                            .onKeyPress(.downArrow) { moveMention(by: 1, in: suggestions, from: selectedMember) }
                            .onKeyPress(.escape) {
                                guard !suggestions.isEmpty else { return .ignored }
                                hidesSuggestions = true
                                highlightedMember = nil
                                return .handled
                            }
                            .background(ComposerKeyboardShortcuts(
                                isEnabled: composerFocused,
                                onReturn: { submit(text, suggestions: suggestions) },
                                pasteImages: pasteImages
                            ))
                            .padding(.vertical, 9)
                        Button { submit(text, suggestions: suggestions) } label: {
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
                        .accessibilityLabel(actionLabel)
                        .help(actionLabel)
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

    private var attachmentButton: some View {
        Button(action: pickAttachments) {
            Image(systemName: "plus")
                .font(.system(size: 15, weight: .medium))
                .foregroundStyle(.secondary)
                .frame(width: 30, height: 34)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .modifier(ChatButtonHover())
        .accessibilityLabel("Attach files")
        .help("Attach files")
    }

    @ViewBuilder private func attachmentDetails(_ attachmentDraft: ComposerAttachmentDraft) -> some View {
        if !attachmentDraft.files.isEmpty {
            ScrollView(.horizontal) {
                HStack(alignment: .bottom, spacing: 6) {
                    ForEach(attachmentDraft.files) { file in
                        ChatAttachmentPreview(file: file) {
                            attachments?.files.removeAll { $0.id == file.id }
                            attachments?.error = nil
                            composerFocused = true
                        }
                    }
                }
                .padding(.horizontal, 12)
            }
            .scrollIndicators(.hidden)
            .padding(.top, 4)
        }
        if attachmentDraft.pendingDrops > 0 {
            HStack(spacing: 6) {
                ProgressView().controlSize(.mini).accessibilityHidden(true)
                Text("Attaching files…").font(.caption).foregroundStyle(.secondary)
            }
            .padding(.horizontal, 14)
        } else if let error = attachmentDraft.error {
            Text(verbatim: error).font(.caption).foregroundStyle(.red)
                .padding(.horizontal, 14)
        } else if attachmentDraft.hasOversizedFiles {
            Text("Files over 25 MB are shared by path with This Mac agents. Keep them in place until the reply finishes.")
                .font(.caption).foregroundStyle(.secondary)
                .padding(.horizontal, 14)
        }
    }

    private func recipientLabel(_ recipients: [UUID]?, members: [TaskChatMember]) -> String? {
        guard !members.isEmpty else { return "Add members to send a message." }
        guard let recipients else { return "Choose a group member for each @mention." }
        guard !recipients.isEmpty else { return nil }
        let chosen = recipients.compactMap { id in members.first(where: { $0.id == id }) }
        return "To " + chosen.map { "@\($0.handle)" }.joined(separator: ", ")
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

    private func mentionPicker(_ suggestions: [TaskChatMember], selectedMember: UUID?,
                               choose: @escaping (TaskChatMember) -> Void) -> some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(spacing: 2) {
                    ForEach(suggestions, id: \.id) { member in
                        Button { choose(member) } label: {
                            TaskChatMemberLine(profile: memberProfile(id: member.id, name: member.name,
                                                                      handle: member.handle,
                                                                      session: model.agents.first { $0.id == member.id },
                                                                      model: model),
                                               session: model.agents.first { $0.id == member.id })
                                .padding(.horizontal, 8).padding(.vertical, 4)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(member.id == selectedMember ? Theme.bubble : .clear,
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

    private func replyBanner(_ target: TaskChatMessage) -> some View {
        let quote = TaskChatQuoteExcerpt(message: target, inComposer: true)
        return HStack(spacing: 4) {
            quote
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(Text("Replying to \(quote.speaker): \(quote.preview)"))
            Button {
                replyTo = nil
                composerFocused = true
            } label: {
                Image(systemName: "xmark")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .frame(width: 28, height: 28)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .modifier(ChatButtonHover())
            .accessibilityLabel("Cancel reply")
            .help("Cancel reply")
        }
        .padding(.trailing, 4)
        .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 8))
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .padding(.horizontal, 8)
    }

    private func chooseMention(_ member: TaskChatMember, in draft: Binding<String>) {
        var text = draft.wrappedValue
        guard let range = mentionRange(in: text) else { return }
        text.replaceSubrange(range, with: "@\(member.handle) ")
        draft.wrappedValue = text
        composerFocused = true
    }

    private func moveMention(by offset: Int, in suggestions: [TaskChatMember], from selectedMember: UUID?) -> KeyPress.Result {
        guard !suggestions.isEmpty else { return .ignored }
        let index = suggestions.firstIndex { $0.id == selectedMember }
        let next = index.map { min(max($0 + offset, 0), suggestions.count - 1) }
            ?? (offset > 0 ? 0 : suggestions.count - 1)
        highlightedMember = suggestions[next].id
        return .handled
    }

    private func composerAction(in draft: String, suggestions: [TaskChatMember]) -> TaskChatRouting.ComposerAction {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        let attachmentDraft = attachments ?? ComposerAttachmentDraft()
        let hasAttachments = !attachmentDraft.files.isEmpty
        let canSend = attachmentDraft.pendingDrops == 0 && !room.members.isEmpty && (!text.isEmpty || hasAttachments)
            && room.addressedRecipients(in: text, hasAttachments: hasAttachments, replyingTo: target) != nil
        let unfinishedMention = !suggestions.isEmpty && mentionRange(in: draft).map {
            room.addressedRecipients(in: String(draft[$0]))?.isEmpty != false
        } == true
        let selection = suggestions.first { $0.id == highlightedMember }
        return TaskChatRouting.composerAction(highlightedMember: selection?.id, suggestedMember: suggestions.first?.id,
                                              hasUnfinishedMention: unfinishedMention, canSend: canSend)
    }

    private func submit(_ draft: Binding<String>, suggestions: [TaskChatMember]) {
        switch composerAction(in: draft.wrappedValue, suggestions: suggestions) {
        case let .completeMention(memberID):
            if let member = suggestions.first(where: { $0.id == memberID }) { chooseMention(member, in: draft) }
            return
        case .none:
            return
        case .send:
            break
        }
        let text = draft.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let attachmentDraft = attachments ?? ComposerAttachmentDraft()
        if taskChats.send(text, to: room.id, attachmentURLs: attachmentDraft.files.map(\.url),
                          replyTo: replyTo) {
            draft.wrappedValue = ""
            attachments = nil
            replyTo = nil
            didSend()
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
                        Text(verbatim: offer.member.name).font(.callout.weight(.medium)).lineLimit(1)
                        if let session = model.agents.first(where: { $0.id == offer.member.id }) {
                            AgentComputerBadge(platform: model.computerPlatform(for: session.config))
                        }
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

private enum TaskChatMessageLayout {
    static let avatarSize: CGFloat = 28
    static let avatarSpacing: CGFloat = 8
    static let messageInset: CGFloat = 10
    static let textLeadingInset = avatarSize + avatarSpacing + messageInset
}

private struct TaskChatAgentRow<Content: View>: View {
    let avatar: AgentAvatar
    @ViewBuilder let content: Content

    var body: some View {
        HStack(alignment: .top, spacing: TaskChatMessageLayout.avatarSpacing) {
            avatar.padding(.top, 8).accessibilityHidden(true)
            content
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, TaskChatMessageLayout.messageInset)
                .padding(.vertical, 8)
        }
    }
}

struct TaskChatMessageRow: View {
    @EnvironmentObject private var model: AppModel
    @State private var isHovered = false
    let message: TaskChatMessage
    let mentionFormatting: ChatMentionFormatting?
    let quote: TaskChatMessage?
    let revealOriginal: (UUID) -> Void
    var attachmentURL: ((Int) -> URL?)? = nil
    var taskActions: ChatTaskMessageMenu? = nil
    var reply: (() -> Void)? = nil
    var rememberAssignment: (() -> Void)? = nil
    var sourceMessageID: String? = nil
    var isEmailDraftEditable = false

    var body: some View {
        content
            .contentShape(Rectangle())
            .onHover { isHovered = $0 }
            .contextMenu {
                if let reply {
                    Button("Reply to This Message", systemImage: "arrowshape.turn.up.left", action: reply)
                }
                if let rememberAssignment { Button("Remember Assignment…", action: rememberAssignment) }
                if let taskActions { taskActions }
            }
            .accessibilityActions {
                if let reply { Button("Reply to this message", action: reply) }
                if let rememberAssignment { Button("Remember Assignment…", action: rememberAssignment) }
                if let taskActions { taskActions }
            }
    }

    @ViewBuilder
    private var content: some View {
        switch message.author {
        case .user:
            userRow
        case let .bot(id, name, avatarColor, avatarImage):
            let platform = model.agents.first { $0.id == id }.map { model.computerPlatform(for: $0.config) }
            let avatar = AgentAvatar(name: name, avatarImage: avatarImage, avatarColor: avatarColor,
                                    size: TaskChatMessageLayout.avatarSize)
            agentRow(name: name, avatar: avatar, platform: platform)
        case .notice:
            VStack(alignment: .leading, spacing: 6) {
                Text(verbatim: message.text).font(.callout).foregroundStyle(.secondary)
                if message.needsOpenRouterKey == true { OpenRouterKeyRecovery() }
            }
            .padding(.leading, TaskChatMessageLayout.textLeadingInset)
        }
    }

    private var userRow: some View {
        let hasBubble = quote != nil || !message.text.isEmpty
        return HStack(alignment: .top, spacing: TaskChatMessageLayout.avatarSpacing) {
            Spacer(minLength: 24)
            replyButton.padding(.top, hasBubble ? 5 : 0)
            VStack(alignment: .trailing, spacing: 4) {
                if message.isSteering == true {
                    Text("Steering · Sent to current turn").font(.caption).foregroundStyle(.secondary)
                }
                if hasBubble {
                    let shape = RoundedRectangle(cornerRadius: 20)
                    VStack(alignment: .leading, spacing: 4) {
                        if let quote {
                            TaskChatReplyQuote(message: quote, revealOriginal: revealOriginal, onBlack: true)
                        }
                        if !message.text.isEmpty {
                            UserPromptBubble(prompt: message.text, mentionRanges: mentionFormatting?.ranges(in:), embedded: true)
                        }
                    }
                    .multilineTextAlignment(.leading)
                    .foregroundStyle(.white)
                    .tint(.white)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
                    .background(.black, in: shape)
                    .overlay {
                        shape.strokeBorder(.white.opacity(0.15)).allowsHitTesting(false)
                    }
                }
                ChatMessageAttachments(names: message.attachmentNames ?? [], previews: message.attachmentPreviews,
                                       attachmentURL: attachmentURL)
            }
        }
    }

    private func agentRow(name: String, avatar: AgentAvatar, platform: AgentComputerPlatform?) -> some View {
        TaskChatAgentRow(avatar: avatar) {
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Text(verbatim: name).font(.callout.weight(.semibold)).lineLimit(1).help(name)
                    if let platform { AgentComputerBadge(platform: platform) }
                    if let sentAt = message.sentAt {
                        Text(sentAt, format: .dateTime.hour().minute())
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize()
                            .help(sentAt.formatted(date: .abbreviated, time: .shortened))
                    }
                    Spacer(minLength: 2)
                    replyButton
                }
                if message.isPartialReply == true {
                    Text(message.wasStopped == true ? "Stopped" : "Partial reply")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if let quote {
                    TaskChatReplyQuote(message: quote, revealOriginal: revealOriginal)
                }
                ChatReplyContent(text: message.text, messageID: sourceMessageID ?? message.id.uuidString,
                                 mentionFormatting: mentionFormatting, latestBlockOnly: message.wasStopped == true,
                                 isEmailDraftEditable: isEmailDraftEditable)
            }
        }
    }

    @ViewBuilder
    private var replyButton: some View {
        if let reply { replyControl(reply) }
    }

    private func replyControl(_ reply: @escaping () -> Void) -> some View {
        Button(action: reply) {
            Label("Reply", systemImage: "arrowshape.turn.up.left")
                .font(.callout)
                .padding(.horizontal, 6)
                .frame(minHeight: 24)
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .modifier(ChatButtonHover())
        .fixedSize()
        .opacity(isHovered ? 1 : 0)
        .disabled(!isHovered)
        .accessibilityHidden(!isHovered)
        .accessibilityLabel("Reply to this message")
        .help("Reply to this message")
    }
}

private struct TaskChatReplyQuote: View {
    let message: TaskChatMessage
    let revealOriginal: (UUID) -> Void
    var onBlack = false

    var body: some View {
        let excerpt = TaskChatQuoteExcerpt(message: message, onBlack: onBlack)
        Button {
            revealOriginal(message.id)
        } label: {
            excerpt
                .padding(.vertical, 3)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(Text("In reply to \(excerpt.speaker): \(excerpt.preview)"))
        .accessibilityHint("Jump to the original message")
        .help("Jump to the original message")
    }
}

private struct TaskChatQuoteExcerpt: View {
    private static let accountName = NSFullUserName().trimmingCharacters(in: .whitespacesAndNewlines)
    let message: TaskChatMessage
    var inComposer = false
    var onBlack = false

    var speaker: String {
        switch message.author {
        case .user: Self.accountName.isEmpty ? String(localized: "You") : Self.accountName
        case let .bot(_, name, _, _): name
        case .notice: "Notice"
        }
    }

    var preview: String { TaskChatReply.preview(of: message) }

    var body: some View {
        if inComposer {
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: speaker)
                    .fontWeight(.semibold)
                    .lineLimit(1)
                Text(verbatim: preview)
                    .foregroundStyle(Color(nsColor: .secondaryLabelColor))
                    .lineLimit(1)
            }
            .font(.caption)
            .multilineTextAlignment(.leading)
            .fixedSize(horizontal: false, vertical: true)
            .padding(.leading, 10).padding(.trailing, 8).padding(.vertical, 5)
            .overlay(alignment: .leading) {
                Rectangle()
                    .fill(Color.primary.opacity(0.5))
                    .frame(width: 3)
                    .allowsHitTesting(false)
                    .accessibilityHidden(true)
            }
        } else {
            let sender = Text(verbatim: speaker).bold()
            let excerpt = Text(verbatim: preview)
            let styledExcerpt = onBlack
                ? excerpt.foregroundStyle(.white.opacity(0.75))
                : excerpt.foregroundStyle(.secondary)
            HStack(spacing: 6) {
                Image(systemName: "arrowshape.turn.up.left")
                    .accessibilityHidden(true)
                Group {
                    if preview.isEmpty {
                        sender
                    } else {
                        Text("\(sender) · \(styledExcerpt)")
                    }
                }
                .lineLimit(1)
            }
            .font(.callout)
        }
    }
}

private struct TaskChatAgentReply: View {
    let text: String
    let mentionFormatting: ChatMentionFormatting?
    let quote: TaskChatMessage?
    let revealOriginal: (UUID) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let quote {
                TaskChatReplyQuote(message: quote, revealOriginal: revealOriginal)
            }
            ChatMarkdown(markdown: text, mentionFormatting: mentionFormatting)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

private struct TaskChatBusyCard: View {
    let offer: TaskChatBusyOffer
    @ObservedObject var session: AgentSession
    let choose: (TaskChatBusyChoice) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(verbatim: offer.senderName.map { "\($0) needs a reply from \(offer.run.displayName), who is busy" }
                ?? "\(offer.run.displayName) is busy")
                .font(.callout.weight(.medium))
            Text(verbatim: offer.text.isEmpty ? "Attachment request" : offer.text)
                .font(.caption).foregroundStyle(.secondary).lineLimit(2)
            HStack {
                Button("Wait") { choose(.wait) }
                    .help("Keep this request in the group’s queue")
                if offer.canSteer || offer.senderName == nil {
                    Button("Steer current work") { choose(.steer) }
                        .disabled(!offer.canSteer || !session.canSteer || session.isSendingSteering)
                        .help(offer.canSteer ? "Send this request into the active turn when it is ready"
                                             : "Steering is unavailable for this request")
                }
                if offer.canClone {
                    Button("Run a clone") { choose(.clone) }
                        .help("Start this request in a separate local session")
                }
            }
            .controlSize(.small)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 10))
    }
}

private struct TaskChatQueuedStatus: View {
    let queue: TaskChatReplyQueue
    let cancel: () -> Void
    @State private var visibleSelectionID: UUID?

    var body: some View {
        let selectionID = queue.selectingAgentFor
        let isChoosing = selectionID != nil && selectionID == visibleSelectionID
        let waitingDetail = isChoosing ? "" : queue.waitingReason ?? ""
        HStack(spacing: 8) {
            ProgressView().controlSize(.mini).accessibilityHidden(true)
            Text(isChoosing ? "Choosing an agent…" : "Waiting to reply…")
                .font(.callout).foregroundStyle(.secondary).lineLimit(1)
                .help(waitingDetail)
                .accessibilityHint(waitingDetail)
            Spacer()
            Button(action: cancel) {
                Image(systemName: "xmark").font(.caption.weight(.semibold))
            }
            .buttonStyle(.borderless)
            .controlSize(.small)
            .help("Cancel queued replies")
            .accessibilityLabel("Cancel queued replies")
        }
        .padding(.leading, TaskChatMessageLayout.textLeadingInset)
        .task(id: selectionID) {
            guard let selectionID else { return }
            do { try await Task.sleep(for: .milliseconds(350)) } catch { return }
            guard !Task.isCancelled else { return }
            visibleSelectionID = selectionID
        }
    }
}

private struct TaskChatLiveRun: View {
    @EnvironmentObject private var model: AppModel
    let name: String
    @ObservedObject var session: AgentSession
    let mentionFormatting: ChatMentionFormatting?
    let quote: TaskChatMessage?
    let revealOriginal: (UUID) -> Void
    let stop: () -> Void
    let revealApproval: (String) -> Void
    let revealActivity: () -> Void
    @State private var showsActivity = false
    @State private var expandedStepID: String?

    var body: some View {
        let approvals = session.pendingActionItems
        let approvalIDs = Set(approvals.map(\.id))
        let transcript = ChatTranscript(session.items)
        let latestReplyID = session.taskProgressMessages.last?.id
        let status = if session.isStopping {
            String(localized: "Stopping…")
        } else if !approvals.isEmpty {
            String(localized: "Needs approval")
        } else {
            activityStatus(in: transcript)
        }
        let avatar = AgentAvatar(config: session.config, size: TaskChatMessageLayout.avatarSize)
        TaskChatAgentRow(avatar: avatar) {
            content(transcript: transcript, latestReplyID: latestReplyID, approvalIDs: approvalIDs, status: status)
        }
        .task(id: showsActivity) {
            guard showsActivity else { return }
            await Task.yield()
            guard !Task.isCancelled else { return }
            revealActivity()
        }
        .task(id: approvals.first?.id) {
            guard let approval = approvals.first else { return }
            await Task.yield()
            guard !Task.isCancelled else { return }
            revealApproval(approval.id)
        }
    }

    private func content(transcript: ChatTranscript, latestReplyID: String?, approvalIDs: Set<String>,
                         status: String) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 8) {
                    Text(verbatim: name).font(.callout.weight(.semibold)).lineLimit(1).help(name)
                    Spacer(minLength: 0)
                    if session.isRunning && approvalIDs.isEmpty && !session.isStopping {
                        ProgressView().controlSize(.mini).accessibilityHidden(true)
                    }
                    Button("Stop", role: .destructive, action: stop)
                        .controlSize(.small).fixedSize().disabled(session.isStopping)
                }
                Button { showsActivity.toggle() } label: {
                    HStack(spacing: 6) {
                        Text(verbatim: status)
                            .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                        Image(systemName: showsActivity ? "chevron.down" : "chevron.right")
                            .font(.caption2.weight(.semibold)).foregroundStyle(.secondary)
                            .accessibilityHidden(true)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(status)
                .accessibilityHint(showsActivity ? "Hide activity" : "Show activity")
            }
            if showsActivity {
                HStack(spacing: 8) {
                    AgentComputerBadge(platform: model.computerPlatform(for: session.config))
                    if let workspace = session.config.codexWorkspaceURL {
                        TaskChatWorkspaceLabel(folder: workspace)
                    }
                }
            }
            ForEach(transcript.rows) { row in
                switch row.content {
                case let .activity(steps):
                    if showsActivity {
                        ChatActivitySteps(steps: steps, isCurrentTurnRunning: session.isRunning && row.isCurrentTurn,
                                          expandedStepSelection: $expandedStepID)
                            .background(Theme.card, in: RoundedRectangle(cornerRadius: 10))
                            .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(Theme.hairline).allowsHitTesting(false) }
                    }
                case let .message(item):
                    // The .user row contains the generated group prompt.
                    if item.id == latestReplyID {
                        TaskChatAgentReply(text: item.text, mentionFormatting: mentionFormatting,
                                           quote: quote, revealOriginal: revealOriginal)
                            .padding(.vertical, 2)
                    } else if approvalIDs.contains(item.id) {
                        ChatRow(item: item).environmentObject(session)
                            .id(TaskChatView.ScrollAnchor.approval(item.id))
                    }
                }
            }
        }
    }

    private func activityStatus(in transcript: ChatTranscript) -> String {
        for row in transcript.rows.reversed() {
            guard row.isCurrentTurn else { break }
            switch row.content {
            case let .activity(steps):
                let summary = ChatActivityBar.Summary(steps: steps, isCurrentTurnRunning: session.isRunning,
                                                      showsWorking: false, didCompleteTurn: row.didCompleteTurn)
                return summary.isWorking ? summary.title : String(localized: "Thinking…")
            case let .message(item):
                if item.kind == .agent { return String(localized: "Writing reply…") }
            }
        }
        return String(localized: "Thinking…")
    }
}

private enum TaskChatEditSheet: Identifiable {
    case rename(TaskChatRoom)
    case members(TaskChatRoom)
    case assignmentMemory(UUID)
    case assignmentCorrection(UUID, UUID)

    var id: UUID {
        switch self {
        case let .rename(room), let .members(room): room.id
        case let .assignmentMemory(roomID): roomID
        case let .assignmentCorrection(_, messageID): messageID
        }
    }

    @MainActor @ViewBuilder var content: some View {
        switch self {
        case let .rename(room): TaskChatRenameSheet(room: room)
        case let .members(room): TaskChatEditor(room: room)
        case let .assignmentMemory(roomID): TaskChatAssignmentMemorySheet(roomID: roomID)
        case let .assignmentCorrection(roomID, messageID):
            TaskChatAssignmentCorrectionSheet(roomID: roomID, messageID: messageID)
        }
    }
}

private struct TaskChatAssignmentCorrectionSheet: View {
    @EnvironmentObject private var taskChats: TaskChats
    @Environment(\.dismiss) private var dismiss
    @State private var responderID: UUID?
    @State private var failure: String?
    let roomID: UUID
    let messageID: UUID

    var body: some View {
        let room = taskChats.rooms.first { $0.id == roomID }
        let request = room?.messages.first { $0.id == messageID }
        let candidates = if let room, let request {
            taskChats.assignmentCandidates(for: request, in: room)
        } else {
            [TaskChatMember]()
        }
        VStack(alignment: .leading, spacing: 12) {
            Text("Remember assignment").font(.headline)
            if let example = request.flatMap(TaskChatResponder.assignmentExample) {
                Text(verbatim: example).foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
            if candidates.isEmpty {
                Text("No eligible group members are available for this request.")
                    .foregroundStyle(.secondary)
            } else {
                Picker("Prefer for similar requests", selection: $responderID) {
                    Text("Choose an agent").tag(nil as UUID?)
                    ForEach(candidates) { member in
                        Text(verbatim: "\(member.name) (@\(member.handle))").tag(Optional(member.id))
                    }
                }
            }
            if let failure {
                Text(verbatim: failure).font(.caption).foregroundStyle(.red)
            }
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }
                Button("Remember") {
                    guard let responderID else { return }
                    if taskChats.rememberAssignment(for: messageID, responderID: responderID, in: roomID) {
                        dismiss()
                    } else {
                        failure = taskChats.error ?? "Couldn’t save the assignment."
                    }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!candidates.contains { $0.id == responderID })
            }
        }
        .padding(16)
        .frame(width: 420)
        .onAppear {
            responderID = room?.assignmentMemory?.first { $0.id == messageID }?.preferredResponderID
        }
    }
}

private struct TaskChatAssignmentMemorySheet: View {
    @EnvironmentObject private var taskChats: TaskChats
    @Environment(\.dismiss) private var dismiss
    @State private var confirmClear = false
    @State private var failure: String?
    let roomID: UUID

    var body: some View {
        let room = taskChats.rooms.first { $0.id == roomID }
        let lessons = room?.assignmentMemory ?? []
        VStack(alignment: .leading, spacing: 12) {
            Text("Assignment memory").font(.headline)
            if lessons.isEmpty {
                Text("Agent S remembers clear agent matches after a reply finishes. You can change or remove them here.")
                    .foregroundStyle(.secondary)
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 12) {
                        ForEach(lessons.reversed()) { lesson in
                            let candidates = if let room, let message = room.messages.first(where: { $0.id == lesson.id }) {
                                taskChats.assignmentCandidates(for: message, in: room)
                            } else {
                                [TaskChatMember]()
                            }
                            let member = room?.members.first { $0.id == lesson.preferredResponderID }
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Menu {
                                        ForEach(candidates) { candidate in
                                            Button {
                                                let saved = taskChats.rememberAssignment(for: lesson.id,
                                                    responderID: candidate.id, in: roomID)
                                                failure = saved ? nil : taskChats.error ?? "Couldn’t save the assignment."
                                            } label: {
                                                if candidate.id == lesson.preferredResponderID {
                                                    Label(candidate.name, systemImage: "checkmark")
                                                } else {
                                                    Text(verbatim: candidate.name)
                                                }
                                            }
                                        }
                                    } label: {
                                        Text(verbatim: member.map { "\($0.name) (@\($0.handle))" } ?? "Unavailable agent")
                                    }
                                    .fixedSize()
                                    .disabled(candidates.isEmpty)
                                    Spacer()
                                    Button("Remove", role: .destructive) {
                                        let removed = taskChats.removeAssignment(lesson.id, in: roomID)
                                        failure = removed ? nil : taskChats.error ?? "Couldn’t remove the assignment."
                                    }
                                }
                                Text(verbatim: lesson.request).foregroundStyle(.secondary)
                                    .textSelection(.enabled)
                                if lesson.automaticallyLearned == true {
                                    Text("Learned automatically").font(.caption).foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxHeight: 260)
            }
            if let failure {
                Text(verbatim: failure).font(.caption).foregroundStyle(.red)
            }
            HStack {
                Button("Clear Memory…") { confirmClear = true }
                    .disabled(lessons.isEmpty)
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(16)
        .frame(width: 440)
        .alert("Clear assignment memory?", isPresented: $confirmClear) {
            Button("Cancel", role: .cancel) {}
            Button("Clear", role: .destructive) {
                if !taskChats.clearAssignmentMemory(in: roomID) {
                    failure = taskChats.error ?? "Couldn’t clear assignment memory."
                } else {
                    failure = nil
                }
            }
        } message: {
            Text("This removes all saved assignment preferences for this group.")
        }
    }
}

private struct TaskChatRenameSheet: View {
    @EnvironmentObject private var taskChats: TaskChats
    @Environment(\.dismiss) private var dismiss
    @FocusState private var nameFocused: Bool
    @State private var name: String
    @State private var failure: String?
    private let roomID: UUID

    init(room: TaskChatRoom) {
        roomID = room.id
        _name = State(initialValue: room.title)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Rename group chat").font(.headline)
            TextField("Name", text: $name)
                .textFieldStyle(.roundedBorder)
                .focused($nameFocused)
            if let failure {
                Text(verbatim: failure).font(.caption).foregroundStyle(.red)
            }
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }
                Button("Rename", action: rename)
                    .keyboardShortcut(.defaultAction)
                    .disabled(trimmedName.isEmpty)
            }
        }
        .padding(16)
        .frame(width: 340)
        .task { nameFocused = true }
        .onChange(of: name) { failure = nil }
    }

    private var trimmedName: String { name.trimmingCharacters(in: .whitespacesAndNewlines) }

    private func rename() {
        guard !trimmedName.isEmpty else { return }
        guard let room = taskChats.rooms.first(where: { $0.id == roomID }) else {
            failure = "This group chat is no longer available."
            return
        }
        // The editor can refresh member routes. Rename only when the name actually changes.
        if trimmedName == room.title ||
            taskChats.save(id: room.id, title: trimmedName, memberIDs: room.members.map(\.id), description: room.description) {
            dismiss()
        } else {
            failure = taskChats.error ?? "Couldn’t save the group name."
        }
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
    @State private var presentedProfileID: UUID?
    @State private var editingMember: TaskChatMember?

    init(room: TaskChatRoom?) {
        self.room = room
        _title = State(initialValue: room?.title ?? "")
        _groupDescription = State(initialValue: room?.description ?? "")
        _memberIDs = State(initialValue: room?.members.map(\.id) ?? [])
    }

    var body: some View {
        let codexAccessChanges = selectedCodexAccessChanges
        let saveLabel = if room == nil { "Create" } else if codexAccessChanges.isEmpty { "Save" } else { "Save Codex access" }
        VStack(alignment: .leading, spacing: 0) {
            Text(room == nil ? "New group chat" : "Manage members")
                .font(.headline).padding(16)
            Divider()
            Form {
                if room != nil {
                    Section("Current members") {
                        if sections.currentMembers.isEmpty {
                            Text("No members yet.").foregroundStyle(.secondary)
                        }
                        ForEach(sections.currentMembers) { profile in
                            memberRow(profile, member: liveRoom?.members.first { $0.id == profile.id },
                                      needsCodexAccessReview: codexAccessChanges.contains(profile.id))
                        }
                    }
                }
                if room == nil { groupDetails }
                if !sections.availableAgents.isEmpty || room == nil {
                    Section(room == nil ? "Members" : "Add members") {
                        ForEach(sections.availableAgents) { profile in
                            memberRow(profile)
                        }
                    }
                }
                if room != nil { groupDetails }
                Section {
                    Text("The group description, messages, and replies are shared with members’ configured models and computers.")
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
                Button(saveLabel) {
                    let accepted = taskChats.save(id: room?.id, title: title, memberIDs: memberIDs,
                                                   description: groupDescription, reviewMemberRoutes: !codexAccessChanges.isEmpty)
                    if accepted { dismiss() }
                    else { showsError = true }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .padding(12)
        }
        .frame(width: GroupMemberSheetLayout.width, height: sheetHeight)
        .modifier(GroupSubscriptionLimits(memberIDs: memberIDs))
        .sheet(item: $editingMember) { member in
            TaskChatProfileEditor(roomID: room?.id, member: member,
                                  config: model.agents.first { $0.id == member.id }?.config)
        }
    }

    private var groupDetails: some View {
        Section {
            TextField("Name", text: $title)
            TextField("Group description", text: $groupDescription,
                      prompt: Text("Purpose and instructions"), axis: .vertical)
                .lineLimit(3...6)
            Text("All agents in the group read this description and follow its instructions when they respond.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    private var selectedCodexAccessChanges: Set<UUID> {
        guard let room else { return [] }
        let selectedMembers = Set(memberIDs).intersection(room.members.map(\.id))
        return Set(model.agents.compactMap { agent in
            guard selectedMembers.contains(agent.id),
                  agent.config.codexWorkspaceURL != room.approvedCodexWorkspace(for: agent.id)
                    || agent.config.localCodexSandboxMode != room.approvedCodexSandboxMode(for: agent.id) else { return nil }
            return agent.id
        })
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

    private func memberRow(_ profile: GroupMemberProfile, member: TaskChatMember? = nil,
                           needsCodexAccessReview: Bool = false) -> some View {
        let session = model.agents.first { $0.id == profile.id }
        let isPresented = Binding(get: { presentedProfileID == profile.id }, set: { presented in
            if presented { presentedProfileID = profile.id }
            else if presentedProfileID == profile.id { presentedProfileID = nil }
        })
        return HStack(alignment: .top, spacing: 12) {
            Toggle(isOn: membership(profile.id)) {
                TaskChatMemberLine(profile: profile, session: session,
                                   needsCodexAccessReview: needsCodexAccessReview)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .toggleStyle(.checkbox)
            .disabled(session == nil && !memberIDs.contains(profile.id))

            Button("Profile") { isPresented.wrappedValue.toggle() }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .fixedSize()
                .accessibilityLabel(Text("Profile for \(session?.config.name ?? profile.name)"))
                .popover(isPresented: isPresented, arrowEdge: .trailing) {
                    TaskChatProfileDetails(row: profile, config: session?.config, member: member) { member in
                        presentedProfileID = nil
                        editingMember = member
                    }
                }
        }
    }

    /// The saved group, not the copy this sheet opened with, so an edited role shows immediately.
    private var liveRoom: TaskChatRoom? {
        guard let room else { return nil }
        return taskChats.rooms.first { $0.id == room.id } ?? room
    }

    /// The rows the dialog draws: current members, then the agents that can still be added.
    private var sections: GroupMemberSections {
        let members = (liveRoom?.members ?? []).map { member in
            memberProfile(id: member.id, name: member.name, handle: member.handle,
                          session: model.agents.first { $0.id == member.id }, model: model,
                          needsCodexAccessReview: selectedCodexAccessChanges.contains(member.id), group: .currentMember,
                          health: health(of: member.id))
        }
        let currentMemberIDs = Set(room?.members.map(\.id) ?? [])
        let available = model.agents
            .filter { !currentMemberIDs.contains($0.id) }
            .map { memberProfile(id: $0.id, name: $0.config.name, handle: nil, session: $0,
                                 model: model, group: .available) }
        return GroupMemberSections(currentMembers: members, available: available)
    }

    /// The record the assignment panel shows, read from this group's runs on the member's setup.
    private func health(of memberID: UUID) -> TaskChatHealth.Status? {
        guard let roomID = liveRoom?.id ?? room?.id,
              let config = model.agents.first(where: { $0.id == memberID })?.config else { return nil }
        return taskChats.health(in: roomID, memberID: memberID, setup: TaskChats.setup(of: config))
    }

    /// Tall enough to show every row and the footer; a long member list scrolls instead.
    private var sheetHeight: Double {
        GroupMemberSheetLayout.sheetHeight(for: sections, showsGroupDetails: true, hasError: showsError)
    }
}

private struct TaskChatProfileDetails: View {
    let row: GroupMemberProfile
    let config: AgentConfig?
    let member: TaskChatMember?
    let edit: (TaskChatMember) -> Void

    var body: some View {
        let summary = config.map {
            AgentProfiles.summary(for: $0, groupRole: member?.groupRole, handle: member?.handle)
        }
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(verbatim: config?.name ?? row.name).font(.headline)
                Spacer()
                if let member {
                    Button("Edit profile") { edit(member) }
                }
            }
            .padding(16)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    Text(verbatim: row.routeLine)
                        .font(.caption).foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                    if let health = row.health {
                        TaskChatMemberStatusCard(health: health)
                    }
                    if let summary {
                        field("Can do", summary.canDo.joined(separator: ", "))
                        field("Good at", summary.goodAt.joined(separator: ", "))
                        field("Can access", summary.canAccess.joined(separator: ", "))
                    }
                    if let member {
                        let role = summary?.groupRole.joined(separator: ", ") ?? member.groupRole
                        field("In this group", role ?? AgentProfileSummary.defaultRole(mention: "@\(member.handle)"))
                    }
                    if let summary {
                        field("Benchmarks", summary.benchmarks ?? "No benchmark results recorded.")
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(16)
            }
        }
        .frame(width: 420, height: 400)
    }

    private func field(_ title: LocalizedStringKey, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.subheadline.weight(.semibold))
            Text(verbatim: value)
                .font(.callout).foregroundStyle(.secondary)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// Edits one member's profile: what it can do, what it is good at, what it can access — and its role
/// in this group. The general fields belong to the agent (every chat); the role belongs to this group.
struct TaskChatProfileEditor: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var taskChats: TaskChats
    @Environment(\.dismiss) private var dismiss
    let roomID: UUID?
    let member: TaskChatMember
    let config: AgentConfig?

    @State private var canDo: String
    @State private var goodAt: String
    @State private var canAccess: String
    @State private var benchmarks: String
    @State private var groupRole: String

    init(roomID: UUID?, member: TaskChatMember, config: AgentConfig?) {
        self.roomID = roomID
        self.member = member
        self.config = config
        _canDo = State(initialValue: config?.profile?.canDo ?? "")
        _goodAt = State(initialValue: config?.profile?.goodAt ?? "")
        _canAccess = State(initialValue: config?.profile?.canAccess ?? "")
        _benchmarks = State(initialValue: config?.profile?.benchmarks ?? "")
        _groupRole = State(initialValue: member.groupRole ?? "")
    }

    var body: some View {
        let defaults = config.map(AgentProfiles.defaults(for:)) ?? AgentProfileDefaults()
        VStack(alignment: .leading, spacing: 0) {
            Text(verbatim: "Profile of @\(member.handle)")
                .font(.headline).padding(16)
            Divider()
            Form {
                if config != nil {
                    Section("About the agent, in every chat") {
                        profileField("Can do", text: $canDo, fallback: defaults.canDo)
                        profileField("Good at", text: $goodAt, fallback: defaults.goodAt)
                        profileField("Can access", text: $canAccess, fallback: defaults.canAccess)
                    }
                    Section("Benchmarks") {
                        TextField("Results", text: $benchmarks,
                                  prompt: Text("Benchmark, result, tested setup, and source"), axis: .vertical)
                            .lineLimit(3...6)
                    }
                }
                Section("In this group") {
                    TextField("Role in this group", text: $groupRole,
                              prompt: Text(verbatim: AgentProfileSummary.defaultRole(mention: "@\(member.handle)")),
                              axis: .vertical)
                        .lineLimit(3...6)
                    Text("Group assignment uses the agent’s skills, access, and role. Empty capability fields use the agent’s settings.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .formStyle(.grouped)
            Divider()
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }
                Button("Save") { save() }
                    .keyboardShortcut(.defaultAction)
            }
            .padding(12)
        }
        .frame(width: 560, height: 520)
    }

    private func profileField(_ title: String, text: Binding<String>, fallback: [String]) -> some View {
        TextField(title, text: text,
                  prompt: Text(verbatim: fallback.joined(separator: ", ")), axis: .vertical)
            .lineLimit(2...4)
    }

    private func save() {
        if let session = model.agents.first(where: { $0.id == member.id }) {
            session.config.profile = AgentProfile(canDo: canDo, goodAt: goodAt, canAccess: canAccess,
                                                  benchmarks: benchmarks).normalized
            model.saveAgents()
        }
        if let roomID {
            taskChats.setGroupRole(groupRole, for: member.id, in: roomID)
        }
        dismiss()
    }
}

private struct TaskChatWorkspaceLabel: View {
    let folder: URL
    var showsFullPath = false

    var body: some View {
        Label {
            Text(verbatim: showsFullPath ? folder.path : folder.lastPathComponent)
                .lineLimit(showsFullPath ? nil : 1).truncationMode(.middle)
        } icon: {
            Image(systemName: "folder")
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .help(folder.path)
        .accessibilityLabel("Workspace folder \(folder.path)")
    }
}

private struct GroupSubscriptionLimits: ViewModifier {
    @EnvironmentObject private var model: AppModel
    let memberIDs: [UUID]

    func body(content: Content) -> some View {
        let routes = model.codexLimitRoutes(for: memberIDs)
        content.task(id: routes) {
            // One reading when the group chat opens; later readings come from the members' turns.
            guard !routes.isEmpty else { return }
            await model.refreshWeeklyLimits(for: routes)
        }
    }
}

/// Builds the row the dialogs draw for an agent: its route, its folder, and the lines that explain
/// its Codex access. A member whose agent is gone still gets a row, marked unavailable.
@MainActor
private func memberProfile(id: UUID, name: String, handle: String?, session: AgentSession?,
                           model: AppModel,
                           needsCodexAccessReview: Bool = false,
                           group: GroupMemberProfile.Group = .currentMember,
                           health: TaskChatHealth.Status? = nil) -> GroupMemberProfile {
    var details: [String] = []
    if let mode = session?.config.localCodexSandboxMode { details.append(mode.title) }
    if needsCodexAccessReview {
        details.append("Save to apply this member\u{2019}s Codex access changes in this group.")
    }
    let route = session.map { model.memoryRoute(for: $0).displayName } ?? "Agent unavailable"
    return GroupMemberProfile(id: id, name: name, handle: handle, route: route,
                              workspace: session?.config.codexWorkspaceURL, details: details, group: group,
                              health: health)
}

private struct TaskChatMemberLine: View {
    @EnvironmentObject private var model: AppModel
    let profile: GroupMemberProfile
    let session: AgentSession?
    var needsCodexAccessReview = false

    var body: some View {
        HStack(spacing: 8) {
            if let session {
                AgentAvatar(config: session.config, size: 24).accessibilityHidden(true)
            } else {
                AgentAvatar(name: profile.name, avatarImage: nil, avatarColor: nil, size: 24).accessibilityHidden(true)
            }
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(verbatim: session?.config.name ?? profile.name).font(.callout.weight(.medium)).lineLimit(1)
                    if let session {
                        AgentComputerBadge(platform: model.computerPlatform(for: session.config))
                    }
                    if let session, let limit = model.weeklyLimit(for: session.config) {
                        TimelineView(.explicit([.distantPast, limit.resetsAt])) { context in
                            if context.date < limit.resetsAt {
                                Text("Weekly limit · \(limit.remainingPercent)% left")
                                    .font(.caption).foregroundStyle(.secondary)
                                    .lineLimit(1)
                                    .help("Resets \(limit.resetsAt.formatted(date: .abbreviated, time: .shortened))")
                            }
                        }
                        .layoutPriority(1)
                    }
                }
                if let health = profile.health {
                    TaskChatMemberStatus(health: health)
                }
                Text(verbatim: profile.routeLine)
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                if let workspace = profile.workspace {
                    TaskChatWorkspaceLabel(folder: workspace, showsFullPath: needsCodexAccessReview)
                }
                ForEach(profile.details, id: \.self) { detail in
                    Text(verbatim: detail).font(.caption).foregroundStyle(.secondary)
                }
            }
        }
    }
}

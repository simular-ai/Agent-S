import AgentSCore
import AppKit
import Markdown
import SwiftUI

struct GroupChatTasksSidebar: View {
    @EnvironmentObject private var taskChats: TaskChats
    @AppStorage private var readReceipts: ChatTaskReadReceipts
    let room: TaskChatRoom
    @Binding var selectedTask: UUID?
    let revealSource: (UUID) -> Void
    let createTask: (TaskChatMessage) -> Void

    init(room: TaskChatRoom, selectedTask: Binding<UUID?>,
         revealSource: @escaping (UUID) -> Void, createTask: @escaping (TaskChatMessage) -> Void) {
        self.room = room
        _selectedTask = selectedTask
        self.revealSource = revealSource
        self.createTask = createTask
        _readReceipts = AppStorage(wrappedValue: ChatTaskReadReceipts(), "groupTaskReadReplies.\(room.id)")
    }

    var body: some View {
        ChatTasksView(messages: room.messages, index: room.taskIndex ?? GroupChatTaskIndex(),
            selectedTask: $selectedTask, readReceipts: $readReceipts,
            isRecognizing: taskChats.recognizingTasksIn.contains(room.id), error: taskChats.error, showsGroupError: true,
            revealSource: revealSource, createTask: createTask,
            moveToTask: { taskChats.moveToTask($0, message: $1, in: room.id) },
            updateTask: { taskChats.updateTask($0, in: room.id, title: $1, status: $2) },
            taskStatus: { taskChats.taskStatus($0, in: room) },
            activeWorkers: { taskID in
                taskChats.activeTaskRuns(taskID, in: room).map { run in
                    let handle = "@\(run.member.handle)"
                    let label = run.cloneNumber.map { "\(handle) · Clone \($0)" } ?? handle
                    return ChatTaskWorker(session: run.session, name: run.displayName, label: label)
                }
            },
            mentionFormatting: room.mentionFormatting,
            attachmentURL: { taskChats.savedAttachment(for: $0, at: $1, in: room.id) },
            fileURL: { taskChats.taskFileURL($0, from: $1, in: room) })
            .task(id: room.id) { taskChats.recognizeTaskHistory(in: room.id) }
    }
}

struct ChatTasksView: View {
    @Environment(\.scenePhase) private var scenePhase
    let messages: [TaskChatMessage]
    let index: GroupChatTaskIndex
    @Binding var selectedTask: UUID?
    @Binding var readReceipts: ChatTaskReadReceipts
    let isRecognizing: Bool
    var error: String? = nil
    var showsGroupError = false
    let revealSource: (UUID) -> Void
    let createTask: (TaskChatMessage) -> Void
    let moveToTask: (UUID?, TaskChatMessage) -> Void
    let updateTask: (UUID, String?, GroupChatTask.Status?) -> Bool
    let taskStatus: (GroupChatTask) -> GroupChatTask.Status
    let activeWorkers: (UUID) -> [ChatTaskWorker]
    let mentionFormatting: ChatMentionFormatting?
    let attachmentURL: (TaskChatMessage, Int) -> URL?
    let fileURL: (URL, TaskChatMessage) -> URL?
    var sourceIDs: [UUID: String] = [:]
    @State private var query = ""
    @State private var statusFilter: GroupChatTask.Status?
    @State private var renaming: GroupChatTask?
    @State private var showsAssets = false
    @State private var outputToReveal: UUID?

    var body: some View {
        Group {
            if let task = index.tasks.first(where: { $0.id == selectedTask }) {
                detail(task)
            } else {
                taskList
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if let error {
                SwiftUI.Text(verbatim: error).font(.caption).foregroundStyle(.red).padding(8)
            }
        }
        .onChange(of: selectedTask) {
            showsAssets = false
            outputToReveal = nil
        }
        .sheet(item: $renaming) { task in
            GroupChatTaskTitleSheet(title: "Rename task", value: task.title, showsGroupError: showsGroupError) { title in
                updateTask(task.id, title, nil)
            }
        }
    }

    private var taskList: some View {
        let (tasks, unreadTasks, previews) = taskListContents
        return VStack(spacing: 0) {
            HStack {
                TextField("Search tasks", text: $query)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 340)
                Spacer()
                Picker("Status", selection: $statusFilter) {
                    SwiftUI.Text("All statuses").tag(nil as GroupChatTask.Status?)
                    ForEach(GroupChatTask.Status.allCases, id: \.self) { status in
                        SwiftUI.Text(status.label).tag(Optional(status))
                    }
                }
                .labelsHidden()
                .fixedSize()
            }
            .padding(.horizontal, 20).padding(.vertical, 12)
            Divider()
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    if isRecognizing {
                        HStack(spacing: 8) {
                            ProgressView().controlSize(.small)
                            SwiftUI.Text("Recognizing tasks…").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    if tasks.isEmpty {
                        let isFiltered = statusFilter != nil || !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        ContentUnavailableView(isFiltered ? "No matching tasks" : "No tasks yet",
                            systemImage: "checklist", description: isFiltered ? nil
                                : SwiftUI.Text("Control-click a message in Chat to create a task."))
                            .frame(maxWidth: .infinity)
                    }
                    ForEach(tasks) { task in
                        taskRow(task, isUnread: unreadTasks.contains(task.id), subtitle: task.summary ?? previews[task.id])
                    }
                }
                .padding(20)
                .frame(maxWidth: 820)
                .frame(maxWidth: .infinity)
            }
        }
    }

    private var taskListContents: (tasks: [GroupChatTask], unread: Set<UUID>, previews: [UUID: String]) {
        let search = query.trimmingCharacters(in: .whitespacesAndNewlines)
        var latest: [UUID: Int] = [:]
        var matches = Set<UUID>()
        var unread = Set<UUID>()
        let tasksByID = Dictionary(index.tasks.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        var previewPositions: [UUID: Int] = [:]
        var previews: [UUID: String] = [:]
        for (position, message) in self.messages.enumerated() {
            guard let taskID = index.taskID(for: message) else { continue }
            latest[taskID] = position
            if readReceipts.isUnread(message) { unread.insert(taskID) }
            if let task = tasksByID[taskID], task.summary == nil,
               message.author != .notice, message.isPartialReply != true {
                let previousDate = previewPositions[taskID].flatMap { self.messages[$0].sentAt }
                if (message.sentAt ?? .distantPast) >= (previousDate ?? .distantPast) {
                    let preview = TaskChatReply.preview(of: message)
                    if !preview.isEmpty, preview.caseInsensitiveCompare(task.title) != .orderedSame {
                        previews[taskID] = preview
                        previewPositions[taskID] = position
                    }
                }
            }
            if !search.isEmpty, message.text.localizedCaseInsensitiveContains(search)
                || (message.attachmentNames ?? []).contains(where: { $0.localizedCaseInsensitiveContains(search) }) {
                matches.insert(taskID)
            }
        }
        let tasks = index.tasks.filter { task in
            (statusFilter == nil || statusFilter == taskStatus(task))
                && (search.isEmpty || task.title.localizedCaseInsensitiveContains(search)
                    || task.summary?.localizedCaseInsensitiveContains(search) == true || matches.contains(task.id))
        }.sorted {
            let left = latest[$0.id, default: -1]
            let right = latest[$1.id, default: -1]
            return left == right ? $0.id.uuidString < $1.id.uuidString : left > right
        }
        return (tasks, unread, previews)
    }

    private func taskRow(_ task: GroupChatTask, isUnread: Bool, subtitle: String?) -> some View {
        let status = taskStatus(task)
        let shape = RoundedRectangle(cornerRadius: 9)
        return Button {
            selectedTask = task.id
        } label: {
            HStack(spacing: 10) {
                SwiftUI.Image(systemName: status.symbol).foregroundStyle(status == .done ? Color.green : Color.accentColor)
                Circle().fill(isUnread ? Color.accentColor : Color.clear).frame(width: 6, height: 6)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    SwiftUI.Text(verbatim: task.title).font(.callout.weight(isUnread ? .bold : .semibold))
                        .lineLimit(1)
                        .help(task.title)
                    if let subtitle {
                        SwiftUI.Text(verbatim: subtitle).font(.caption).foregroundStyle(.secondary)
                            .lineLimit(1)
                            .help(subtitle)
                    }
                    ForEach(activeWorkers(task.id)) { worker in
                        ChatTaskWorkerRow(worker: worker)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                SwiftUI.Text(status.label).font(.caption).foregroundStyle(.secondary)
                SwiftUI.Image(systemName: "chevron.right").font(.caption.weight(.semibold)).foregroundStyle(.tertiary)
            }
            .padding(12)
            .background(Theme.card, in: shape)
            .overlay { shape.strokeBorder(Theme.hairline).allowsHitTesting(false) }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityValue(isUnread ? SwiftUI.Text("Unread") : SwiftUI.Text(""))
        .modifier(ChatButtonHover(shape: AnyShape(shape)))
    }

    private func detail(_ task: GroupChatTask) -> some View {
        let messages = index.messages(for: task.id, in: self.messages)
        // Replies stay next to their requests in the transcript, even when they finish out of order.
        let recentMessages = messages.enumerated().sorted { lhs, rhs in
            let left = lhs.element.sentAt ?? .distantPast
            let right = rhs.element.sentAt ?? .distantPast
            return left == right ? lhs.offset > rhs.offset : left > right
        }.map(\.element)
        let status = taskStatus(task)
        return GeometryReader { geometry in
            let showsAssetsInline = geometry.size.width >= 600
            VStack(spacing: 0) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Button { selectedTask = nil } label: { Label("All tasks", systemImage: "chevron.left").labelStyle(.iconOnly) }
                            .buttonStyle(.link)
                            .help("All tasks")
                        Spacer()
                        if !showsAssetsInline {
                            Button { showsAssets.toggle() } label: {
                                if showsAssets {
                                    Label("Conversation", systemImage: "bubble.left")
                                } else {
                                    Label("Assets", systemImage: "paperclip")
                                }
                            }
                            .fixedSize()
                        }
                        Menu {
                            ForEach(GroupChatTask.Status.allCases, id: \.self) { state in
                                Button {
                                    _ = updateTask(task.id, nil, state)
                                } label: {
                                    if status == state { Label(state.label, systemImage: "checkmark") }
                                    else { SwiftUI.Text(state.label) }
                                }
                            }
                            Divider()
                            Button("Rename task…", systemImage: "pencil") { renaming = task }
                        } label: {
                            Label(status.label, systemImage: status.symbol)
                        }
                        .fixedSize()
                    }
                    SwiftUI.Text(verbatim: task.title).font(.title3.weight(.semibold))
                        .lineLimit(2).textSelection(.enabled)
                        .help(task.title)
                        .accessibilityAddTraits(.isHeader)
                    if let summary = task.summary {
                        SwiftUI.Text(verbatim: summary).font(.callout).foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                }
                .padding(.horizontal, 20).padding(.vertical, 12)
                Divider()
                if !showsAssetsInline && showsAssets {
                    assetPanel(GroupChatTaskAsset.collect(from: recentMessages))
                } else {
                    HStack(spacing: 0) {
                        conversation(messages, taskID: task.id, recentMessages: recentMessages)
                            .frame(maxWidth: .infinity)
                        if showsAssetsInline {
                            Divider()
                            assetPanel(GroupChatTaskAsset.collect(from: recentMessages)).frame(width: 210)
                        }
                    }
                }
            }
        }
        .id(task.id)
    }

    @ViewBuilder
    private func taskOverview(_ taskID: UUID, recentMessages: [TaskChatMessage]) -> some View {
        let latestOutput = recentMessages.first {
            $0.agentAuthorID != nil && $0.isPartialReply != true
                && !TaskChatReply.preview(of: $0).isEmpty
        }
        let activeAgents = Set(activeWorkers(taskID).map(\.name)).sorted()
        var seenNames = Set(activeAgents)
        let agents = activeAgents + recentMessages.compactMap { message -> String? in
            guard case let .bot(_, name, _, _, _) = message.author, seenNames.insert(name).inserted else { return nil }
            return name
        }
        if latestOutput != nil || !agents.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                if let latestOutput {
                    HStack {
                        SwiftUI.Text("Latest output").font(.subheadline.weight(.semibold))
                        Spacer()
                        Button("Show reply") { outputToReveal = latestOutput.id }
                            .buttonStyle(.link)
                    }
                    SwiftUI.Text(verbatim: TaskChatReply.preview(of: latestOutput, limit: 220))
                        .font(.callout).lineLimit(3)
                }
                if !agents.isEmpty {
                    let names = agents.formatted(.list(type: .and))
                    SwiftUI.Text("Agents: \(names)")
                        .font(.caption).foregroundStyle(.secondary).lineLimit(2)
                }
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 9))
        }
    }

    private func conversation(_ messages: [TaskChatMessage], taskID: UUID, recentMessages: [TaskChatMessage]) -> some View {
        let messagesByID = Dictionary(self.messages.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        let taskMessageIDs = Set(messages.map(\.id))
        let unreadReplyIDs = scenePhase == .active ? Set(messages.lazy.filter(readReceipts.isUnread).map(\.id)) : []
        return ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 16) {
                    taskOverview(taskID, recentMessages: recentMessages)
                    ForEach(messages) { message in
                        let parentID = TaskChatReply.quotedMessageID(for: message)
                            ?? (message.author == .user ? index.parentMessageID(for: message.id) : nil)
                        VStack(alignment: .trailing, spacing: 3) {
                            TaskChatMessageRow(message: message, mentionFormatting: mentionFormatting,
                                quote: parentID.flatMap { messagesByID[$0] },
                                revealOriginal: { id in
                                    if taskMessageIDs.contains(id) { proxy.scrollTo(id, anchor: .center) }
                                    else { revealSource(id) }
                                },
                                attachmentURL: { attachmentURL(message, $0) },
                                taskActions: ChatTaskMessageMenu(index: index, message: message, moveToTask: moveToTask,
                                    createTask: { createTask(message) }, openTask: { selectedTask = $0 },
                                    revealSource: { revealSource(message.id) }),
                                sourceMessageID: sourceIDs[message.id])
                            HStack {
                                if let sentAt = message.sentAt {
                                    SwiftUI.Text(sentAt, format: .dateTime.month().day().hour().minute())
                                        .foregroundStyle(.secondary)
                                }
                                Button { revealSource(message.id) } label: {
                                    Label("In chat", systemImage: "arrow.up.right")
                                }
                                .buttonStyle(.link)
                                .accessibilityLabel("Show original message in chat")
                            }
                            .font(.caption2)
                        }
                        .id(message.id)
                    }
                    ForEach(activeWorkers(taskID)) { worker in
                        ChatTaskWorkerRow(worker: worker)
                    }
                }
                .padding(18)
                .frame(maxWidth: 820)
                .frame(maxWidth: .infinity)
            }
            .onChange(of: outputToReveal) {
                guard let id = outputToReveal, taskMessageIDs.contains(id) else { return }
                proxy.scrollTo(id, anchor: .top)
                outputToReveal = nil
            }
        }
        .onChange(of: unreadReplyIDs, initial: true) { _, ids in
            guard !ids.isEmpty else { return }
            readReceipts.markRead(ids)
        }
    }

    private func assetPanel(_ assets: [GroupChatTaskAsset]) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            SwiftUI.Text("Assets").font(.headline).padding(14)
                .accessibilityAddTraits(.isHeader)
            Divider()
            if assets.isEmpty {
                SwiftUI.Text("No files or links yet").font(.caption).foregroundStyle(.secondary)
                    .padding(14)
                Spacer()
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 8) {
                        ForEach(assets) { asset in assetRow(asset) }
                    }
                    .padding(10)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private func assetRow(_ asset: GroupChatTaskAsset) -> some View {
        let url: URL?
        let preview: Data?
        let symbol: String
        switch asset.kind {
        case let .attachment(position):
            url = attachmentURL(asset.message, position)
            preview = asset.message.attachmentPreviews.flatMap { $0.indices.contains(position) ? $0[position] : nil }
            symbol = preview == nil ? "doc" : "photo"
        case let .link(destination):
            url = destination.isFileURL ? fileURL(destination, asset.message) : destination
            preview = nil
            symbol = destination.isFileURL ? "doc" : "link"
        }
        return VStack(alignment: .leading, spacing: 4) {
            if let preview, let image = NSImage(data: preview), image.size.width > 0, image.size.height > 0 {
                SwiftUI.Image(nsImage: image)
                    .resizable().scaledToFit()
                    .frame(maxWidth: .infinity, maxHeight: 104)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                    .accessibilityHidden(true)
            }
            if let url, url.isFileURL {
                Button { NSWorkspace.shared.open(url) } label: { assetLabel(asset.title, symbol: symbol) }
                    .buttonStyle(.link)
                    .help(url.path)
            } else if let url {
                SwiftUI.Link(destination: url) { assetLabel(asset.title, symbol: symbol) }
                    .accessibilityLabel(SwiftUI.Text(verbatim: asset.title))
                    .help(url.absoluteString)
            } else {
                assetLabel(asset.title, symbol: symbol)
                SwiftUI.Text(preview == nil ? "File unavailable" : "Preview only")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
        .font(.caption)
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 7))
        .contextMenu {
            Button("Show in chat", systemImage: "arrow.up.right") { revealSource(asset.message.id) }
        }
    }

    private func assetLabel(_ title: String, symbol: String) -> some View {
        Label { SwiftUI.Text(verbatim: title).lineLimit(2) } icon: { SwiftUI.Image(systemName: symbol) }
    }
}

struct ChatTaskWorker: Identifiable {
    let id: UUID
    let session: AgentSession
    let name: String
    let label: String

    @MainActor
    init(session: AgentSession, name: String, label: String) {
        id = session.id
        self.session = session
        self.name = name
        self.label = label
    }
}

private struct ChatTaskWorkerRow: View {
    private let worker: ChatTaskWorker
    @ObservedObject private var session: AgentSession

    init(worker: ChatTaskWorker) {
        self.worker = worker
        session = worker.session
    }

    var body: some View {
        let status = TaskChatLiveStatus.status(for: session, needsApproval: !session.pendingActionItems.isEmpty)
        let identification = worker.name == worker.label ? worker.name : "\(worker.name) (\(worker.label))"
        HStack(spacing: 5) {
            AgentAvatar(config: session.config, size: 16)
                .accessibilityHidden(true)
            SwiftUI.Text(verbatim: worker.label)
                .fontWeight(.medium)
            SwiftUI.Text("·").foregroundStyle(.secondary).accessibilityHidden(true)
            SwiftUI.Text(verbatim: status)
                .foregroundStyle(.secondary)
        }
        .font(.caption)
        .lineLimit(1)
        .help("\(identification)\n\(status)")
        .accessibilityElement(children: .combine)
    }
}

struct ChatTaskMessageMenu: View {
    let index: GroupChatTaskIndex
    let message: TaskChatMessage
    let moveToTask: (UUID?, TaskChatMessage) -> Void
    let createTask: () -> Void
    let openTask: (UUID) -> Void
    var revealSource: (() -> Void)? = nil

    var body: some View {
        let current = index.taskID(for: message)
        let otherTasks = index.tasks.reversed().filter { $0.id != current }
        if let revealSource {
            Button("Show in Chat", systemImage: "arrow.up.right", action: revealSource)
        } else if let current {
            Button("Open Task", systemImage: "checklist") { openTask(current) }
        }
        Button("Create Task…", systemImage: "plus", action: createTask)
        if !otherTasks.isEmpty {
            Menu(current == nil ? "Add to Task" : "Move to Task") {
                ForEach(otherTasks) { task in
                    Button(task.title) { moveToTask(task.id, message) }
                }
            }
        }
        if current != nil {
            Button("Remove from Task") { moveToTask(nil, message) }
        }
    }
}

struct GroupChatTaskTitleSheet: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var taskChats: TaskChats
    let title: String
    @State var value: String
    var showsGroupError = false
    let save: (String) -> Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            SwiftUI.Text(title).font(.headline)
            TextField("Task title", text: $value)
            if showsGroupError, let error = taskChats.error {
                SwiftUI.Text(verbatim: error).font(.caption).foregroundStyle(.red)
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Save") { if save(value) { dismiss() } }
                    .keyboardShortcut(.defaultAction)
                    .disabled(GroupChatTaskRecognition.cleanTitle(value).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 390)
    }
}

private struct GroupChatTaskAsset: Identifiable {
    enum Kind {
        case attachment(Int)
        case link(URL)
    }

    let id: String
    let title: String
    let message: TaskChatMessage
    let kind: Kind

    static func collect(from messages: [TaskChatMessage]) -> [Self] {
        var seen = Set<String>()
        return messages.flatMap { message -> [Self] in
            let attachments = (message.attachmentNames ?? []).enumerated().map { index, name in
                Self(id: "\(message.id)-\(index)", title: name, message: message, kind: .attachment(index))
            }
            let links = links(in: message.text).compactMap { label, url -> Self? in
                let id = url.isFileURL
                    ? "\(message.agentAuthorID?.uuidString ?? "user")/\(url.absoluteString)" : url.absoluteString
                guard seen.insert(id).inserted else { return nil }
                return Self(id: id, title: label, message: message, kind: .link(url))
            }
            return attachments + links
        }
    }

    private final class LinkList {
        let links: [(String, URL)]

        init(_ links: [(String, URL)]) { self.links = links }
    }

    private static let linkCache: NSCache<NSString, LinkList> = {
        let cache = NSCache<NSString, LinkList>()
        cache.countLimit = 256
        cache.totalCostLimit = 2 * 1024 * 1024
        return cache
    }()

    private static func links(in text: String) -> [(String, URL)] {
        let key = text as NSString
        if let cached = linkCache.object(forKey: key) { return cached.links }
        let links = links(in: Document(parsing: text))
        linkCache.setObject(LinkList(links), forKey: key, cost: text.utf8.count)
        return links
    }

    private static func links(in node: any Markup) -> [(String, URL)] {
        if let link = node as? Markdown.Link, let destination = link.destination, let url = supportedURL(destination) {
            let label = link.plainText
            return [(label.isEmpty ? url.lastPathComponent : label, url)]
        }
        if let image = node as? Markdown.Image, let source = image.source, let url = supportedURL(source) {
            let label = image.plainText
            return [(label.isEmpty ? url.lastPathComponent : label, url)]
        }
        if let text = node as? Markdown.Text {
            return ChatURLDetector.ranges(in: text.string).compactMap { range in
                let label = String(text.string[range])
                return supportedURL(ChatURLDetector.destination(for: label)).map { (label, $0) }
            }
        }
        return node.children.flatMap(links(in:))
    }

    private static func supportedURL(_ destination: String) -> URL? {
        if let file = ChatURLDetector.localFileURL(for: destination) { return file }
        guard let url = URL(string: destination), let scheme = url.scheme?.lowercased() else { return nil }
        if scheme == "file", url.host == nil || url.host == "" || url.host == "localhost" { return url }
        guard ["https", "http"].contains(scheme), url.host != nil else { return nil }
        return url
    }
}

private extension GroupChatTask.Status {
    var label: String {
        switch self {
        case .open: "Open"
        case .inProgress: "In progress"
        case .done: "Done"
        }
    }

    var symbol: String {
        switch self {
        case .open: "circle"
        case .inProgress: "circle.lefthalf.filled"
        case .done: "checkmark.circle.fill"
        }
    }
}

import AgentSCore
import AppKit
import Markdown
import SwiftUI

struct GroupChatTasksView: View {
    @EnvironmentObject private var taskChats: TaskChats
    let room: TaskChatRoom
    @Binding var selectedTask: UUID?
    let revealSource: (UUID) -> Void
    let createTask: (TaskChatMessage) -> Void
    @State private var query = ""
    @State private var statusFilter: GroupChatTask.Status?
    @State private var renaming: GroupChatTask?
    @State private var showsAssets = false
    @State private var showsOverview = false
    @State private var outputToReveal: UUID?
    @State private var assetPanelRequests = 0
    @AccessibilityFocusState private var assetsHeadingFocused: Bool

    private var index: GroupChatTaskIndex { room.taskIndex ?? GroupChatTaskIndex() }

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
            if let error = taskChats.error {
                SwiftUI.Text(verbatim: error).font(.caption).foregroundStyle(.red).padding(8)
            }
        }
        .task(id: room.id) { taskChats.recognizeTaskHistory(in: room.id) }
        .onChange(of: selectedTask) {
            showsOverview = false
            showsAssets = false
            outputToReveal = nil
        }
        .sheet(item: $renaming) { task in
            GroupChatTaskTitleSheet(title: "Rename task", value: task.title) { title in
                taskChats.updateTask(task.id, in: room.id, title: title)
            }
        }
    }

    private var taskList: some View {
        let suggestions = room.messages.reversed().compactMap { message -> (TaskChatMessage, GroupChatTask)? in
            guard case let .suggested(id) = index.decisions[message.id],
                  let task = index.tasks.first(where: { $0.id == id }) else { return nil }
            return (message, task)
        }
        let tasks = filteredTasks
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
                    if taskChats.recognizingTasksIn.contains(room.id) {
                        HStack(spacing: 8) {
                            ProgressView().controlSize(.small)
                            SwiftUI.Text("Recognizing tasks…").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    if !suggestions.isEmpty, query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                       statusFilter == nil {
                        SwiftUI.Text("Suggestions").font(.headline)
                        ForEach(suggestions, id: \.0.id) { message, task in
                            suggestion(for: message, task: task)
                        }
                        Divider()
                    }
                    if tasks.isEmpty {
                        let isFiltered = statusFilter != nil || !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        ContentUnavailableView(isFiltered ? "No matching tasks" : "No tasks yet",
                            systemImage: "checklist", description: isFiltered ? nil
                                : SwiftUI.Text("Control-click a message in Chat to create a task."))
                            .frame(maxWidth: .infinity)
                    }
                    ForEach(tasks) { task in
                        taskRow(task)
                    }
                }
                .padding(20)
                .frame(maxWidth: 820)
                .frame(maxWidth: .infinity)
            }
        }
    }

    private var filteredTasks: [GroupChatTask] {
        let search = query.trimmingCharacters(in: .whitespacesAndNewlines)
        var latest: [UUID: Int] = [:]
        var matches = Set<UUID>()
        for (position, message) in room.messages.enumerated() {
            guard let taskID = index.taskID(for: message) else { continue }
            latest[taskID] = position
            if !search.isEmpty, message.text.localizedCaseInsensitiveContains(search)
                || (message.attachmentNames ?? []).contains(where: { $0.localizedCaseInsensitiveContains(search) }) {
                matches.insert(taskID)
            }
        }
        return index.tasks.filter { task in
            (statusFilter == nil || statusFilter == taskChats.taskStatus(task, in: room))
                && (search.isEmpty || task.title.localizedCaseInsensitiveContains(search) || matches.contains(task.id))
        }.sorted { latest[$0.id, default: -1] > latest[$1.id, default: -1] }
    }

    private func taskRow(_ task: GroupChatTask) -> some View {
        let status = taskChats.taskStatus(task, in: room)
        return Button {
            selectedTask = task.id
        } label: {
            HStack(spacing: 10) {
                SwiftUI.Image(systemName: status.symbol).foregroundStyle(status == .done ? Color.green : Color.accentColor)
                SwiftUI.Text(verbatim: task.title).font(.callout.weight(.semibold))
                    .frame(maxWidth: .infinity, alignment: .leading)
                SwiftUI.Text(status.label).font(.caption).foregroundStyle(.secondary)
                SwiftUI.Image(systemName: "chevron.right").font(.caption.weight(.semibold)).foregroundStyle(.tertiary)
            }
            .padding(12)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 9))
            .overlay { RoundedRectangle(cornerRadius: 9).strokeBorder(Theme.hairline).allowsHitTesting(false) }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .modifier(ChatButtonHover())
    }

    private func suggestion(for message: TaskChatMessage, task: GroupChatTask) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Button { revealSource(message.id) } label: {
                SwiftUI.Text(verbatim: TaskChatReply.preview(of: message, limit: 180)).lineLimit(2)
            }
            .buttonStyle(.link)
            HStack {
                SwiftUI.Text("Add to \(task.title)?")
                    .lineLimit(2)
                    .foregroundStyle(.secondary)
                Spacer(minLength: 8)
                Button("Add") { taskChats.moveToTask(task.id, message: message, in: room.id) }
                Menu {
                    Button("Create separate task") { createTask(message) }
                    Button("Dismiss suggestion") { taskChats.moveToTask(nil, message: message, in: room.id) }
                } label: {
                    SwiftUI.Image(systemName: "ellipsis.circle").accessibilityLabel("More suggestion actions")
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .fixedSize()
            }
            .font(.callout)
        }
        .padding(12)
        .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 9))
    }

    private func detail(_ task: GroupChatTask) -> some View {
        let messages = index.messages(for: task.id, in: room.messages)
        let assets = GroupChatTaskAsset.collect(from: messages)
        let status = taskChats.taskStatus(task, in: room)
        return GeometryReader { geometry in
            let showsAssetsInline = geometry.size.width >= 600
            VStack(spacing: 0) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Button { selectedTask = nil } label: { Label("All tasks", systemImage: "chevron.left") }
                            .buttonStyle(.link)
                        Spacer()
                        Button { showsOverview.toggle() } label: {
                            Label("Overview", systemImage: "info.circle")
                        }
                        .fixedSize()
                        .help("Show task overview")
                        .popover(isPresented: $showsOverview, arrowEdge: .bottom) {
                            taskOverview(task, messages: messages, showsAssetsInline: showsAssetsInline)
                        }
                        if !showsAssetsInline {
                            Button { showsAssets = true } label: {
                                Label("Assets (\(assets.count))", systemImage: "paperclip")
                            }
                        }
                        Menu {
                            ForEach(GroupChatTask.Status.allCases, id: \.self) { state in
                                Button {
                                    taskChats.updateTask(task.id, in: room.id, status: state)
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
                    SwiftUI.Text(verbatim: task.title).font(.title2.weight(.semibold)).textSelection(.enabled)
                }
                .padding(.horizontal, 20).padding(.vertical, 12)
                Divider()
                HStack(spacing: 0) {
                    conversation(messages, taskID: task.id)
                        .frame(maxWidth: .infinity)
                    if showsAssetsInline {
                        Divider()
                        assetPanel(assets).frame(width: 230)
                    }
                }
            }
        }
        .id(task.id)
        .sheet(isPresented: $showsAssets) {
            VStack(spacing: 0) {
                assetPanel(assets)
                Divider()
                HStack {
                    Spacer()
                    Button("Done") { showsAssets = false }.keyboardShortcut(.cancelAction)
                }
                .padding(12)
            }
            .frame(width: 360, height: 430)
        }
    }

    private func taskOverview(_ task: GroupChatTask, messages: [TaskChatMessage],
                              showsAssetsInline: Bool) -> some View {
        // Replies stay next to their requests in the transcript, even when they finish out of order.
        let recentMessages = messages.enumerated().sorted { lhs, rhs in
            let left = lhs.element.sentAt ?? .distantPast
            let right = rhs.element.sentAt ?? .distantPast
            return left == right ? lhs.offset > rhs.offset : left > right
        }.map(\.element)
        let latestOutput = recentMessages.first {
            $0.agentAuthorID != nil && $0.isPartialReply != true
                && !TaskChatReply.preview(of: $0).isEmpty
        }
        let activeAgents = taskChats.activeTaskMembers(task.id, in: room)
        var seenNames = Set(activeAgents)
        let agents = activeAgents + recentMessages.compactMap { message -> String? in
            guard case let .bot(_, name, _, _) = message.author, seenNames.insert(name).inserted else { return nil }
            return name
        }
        let recentAssets = GroupChatTaskAsset.collect(from: recentMessages).prefix(3)

        return VStack(alignment: .leading, spacing: 12) {
            SwiftUI.Text("Task overview").font(.headline).accessibilityAddTraits(.isHeader)
            SwiftUI.Text(verbatim: task.title).font(.subheadline).foregroundStyle(.secondary).lineLimit(2)
            if latestOutput == nil, agents.isEmpty, recentAssets.isEmpty {
                SwiftUI.Text("No agent replies or assets yet").font(.callout).foregroundStyle(.secondary)
            }
            if let latestOutput {
                VStack(alignment: .leading, spacing: 5) {
                    SwiftUI.Text("Latest output").font(.subheadline.weight(.semibold))
                    SwiftUI.Text(verbatim: TaskChatReply.preview(of: latestOutput, limit: 220))
                        .font(.callout).lineLimit(3)
                    Button("Show reply") {
                        showsOverview = false
                        outputToReveal = latestOutput.id
                    }
                    .buttonStyle(.link)
                }
            }
            if !agents.isEmpty {
                VStack(alignment: .leading, spacing: 5) {
                    SwiftUI.Text("Agents").font(.subheadline.weight(.semibold))
                    SwiftUI.Text(verbatim: agents.formatted(.list(type: .and)))
                        .font(.callout).foregroundStyle(.secondary)
                }
            }
            if !recentAssets.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        SwiftUI.Text("Recent assets").font(.subheadline.weight(.semibold))
                        Spacer()
                        Button("View all") {
                            showsOverview = false
                            if showsAssetsInline { assetPanelRequests += 1 }
                            else { showsAssets = true }
                        }
                        .buttonStyle(.link)
                        .accessibilityLabel("View all task assets")
                    }
                    ForEach(recentAssets) { asset in
                        assetRow(asset, previewHeight: 44)
                    }
                }
            }
        }
        .padding(16)
        .frame(width: 340, alignment: .leading)
    }

    private func conversation(_ messages: [TaskChatMessage], taskID: UUID) -> some View {
        let messagesByID = Dictionary(room.messages.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        let taskMessageIDs = Set(messages.map(\.id))
        return ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 16) {
                    ForEach(messages) { message in
                        VStack(alignment: .trailing, spacing: 3) {
                            TaskChatMessageRow(message: message, mentionRanges: room.mentionRanges(in:),
                                quote: TaskChatReply.quotedMessageID(for: message).flatMap { messagesByID[$0] },
                                revealOriginal: { id in
                                    if taskMessageIDs.contains(id) { proxy.scrollTo(id, anchor: .center) }
                                    else { revealSource(id) }
                                },
                                attachmentURL: { taskChats.savedAttachment(for: message, at: $0, in: room.id) },
                                taskActions: GroupChatTaskMessageMenu(room: room, message: message,
                                    createTask: { createTask(message) }, openTask: { selectedTask = $0 },
                                    revealSource: { revealSource(message.id) }))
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
                    ForEach(taskChats.activeTaskMembers(taskID, in: room), id: \.self) { name in
                        HStack {
                            ProgressView().controlSize(.small)
                            SwiftUI.Text("\(name) is working…").font(.caption).foregroundStyle(.secondary)
                        }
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
    }

    private func assetPanel(_ assets: [GroupChatTaskAsset]) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            SwiftUI.Text("Assets").font(.headline).padding(14)
                .accessibilityAddTraits(.isHeader)
                .accessibilityFocused($assetsHeadingFocused)
            Divider()
            if assets.isEmpty {
                SwiftUI.Text("No files or links yet").font(.caption).foregroundStyle(.secondary)
                    .padding(14)
                Spacer()
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 8) {
                            ForEach(assets) { asset in assetRow(asset) }
                        }
                        .padding(10)
                    }
                    .onChange(of: assetPanelRequests) {
                        if let first = assets.first { proxy.scrollTo(first.id, anchor: .top) }
                        assetsHeadingFocused = true
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private func assetRow(_ asset: GroupChatTaskAsset, previewHeight: CGFloat = 104) -> some View {
        let url: URL?
        let preview: Data?
        let symbol: String
        switch asset.kind {
        case let .attachment(position):
            url = taskChats.savedAttachment(for: asset.message, at: position, in: room.id)
            preview = asset.message.attachmentPreviews.flatMap { $0.indices.contains(position) ? $0[position] : nil }
            symbol = preview == nil ? "doc" : "photo"
        case let .link(destination):
            url = destination.isFileURL ? taskChats.taskFileURL(destination, from: asset.message, in: room) : destination
            preview = nil
            symbol = destination.isFileURL ? "doc" : "link"
        }
        return VStack(alignment: .leading, spacing: 4) {
            if let preview, let image = NSImage(data: preview), image.size.width > 0, image.size.height > 0 {
                SwiftUI.Image(nsImage: image)
                    .resizable().scaledToFit()
                    .frame(maxWidth: .infinity, maxHeight: previewHeight)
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

struct GroupChatTaskMessageMenu: View {
    @EnvironmentObject private var taskChats: TaskChats
    let room: TaskChatRoom
    let message: TaskChatMessage
    let createTask: () -> Void
    let openTask: (UUID) -> Void
    var revealSource: (() -> Void)? = nil

    var body: some View {
        let index = room.taskIndex ?? GroupChatTaskIndex()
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
                    Button(task.title) { taskChats.moveToTask(task.id, message: message, in: room.id) }
                }
            }
        }
        if current != nil {
            Button("Remove from Task") { taskChats.moveToTask(nil, message: message, in: room.id) }
        }
    }
}

struct GroupChatTaskTitleSheet: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var taskChats: TaskChats
    let title: String
    @State var value: String
    let save: (String) -> Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            SwiftUI.Text(title).font(.headline)
            TextField("Task title", text: $value)
            if let error = taskChats.error {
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
            let links = links(in: Document(parsing: message.text)).compactMap { label, url -> Self? in
                let id = url.isFileURL
                    ? "\(message.agentAuthorID?.uuidString ?? "user")/\(url.absoluteString)" : url.absoluteString
                guard seen.insert(id).inserted else { return nil }
                return Self(id: id, title: label, message: message, kind: .link(url))
            }
            return attachments + links
        }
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

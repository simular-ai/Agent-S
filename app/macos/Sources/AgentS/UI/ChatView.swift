import SwiftUI
import UniformTypeIdentifiers
import AgentSCore

/// The conversation: messages, replies, and expandable runs of tool steps.
/// The pill on top switches the model; the Computer button opens the screen beside the chat.
struct ChatView: View {
    @State private var resizingTranscript = false
    @EnvironmentObject private var taskChats: TaskChats
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var agent: AgentSession
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let sidebarControls: ChatSidebarControls
    let showsSidebar: Bool
    @Binding var selectedTask: UUID?
    @Binding var newTask: TaskChatMessage?
    @Binding var actionItem: ActionItem?
    let discoveryRequest: UUID?
    let showTasks: () -> Void
    @State private var drafts: [UUID: String] = [:]
    @State private var draftMentions: [UUID: DraftMention] = [:]
    @State private var attachmentDrafts: [UUID: ComposerAttachmentDraft] = [:]
    @State private var attachmentPickerConversation: UUID?
    @State private var showsAttachmentPicker = false
    @State private var isFileDropTargeted = false
    @State private var highlightedMentionID: UUID?
    @State private var dismissesMentionSuggestions = false
    @FocusState private var composerFocused: Bool
    @ScaledMetric(relativeTo: .callout) private var followUpRowHeight: CGFloat = 26
    @State private var followsLatest = true
    @State private var transcriptViewport: CGSize?
    @State private var transcriptCache = ChatTranscriptCache()
    @State private var showsOpenRouterCatalog = false
    @State private var showsOpenRouterSettings = false
    @State private var showsCustomModelSettings = false
    @State private var showsAccountModelCatalog = false
    @State private var showsOllamaCatalog = false
    @State private var showsBoxSignIn = false
    @State private var handoff: HandoffRequest?

    private enum TranscriptAnchor: Hashable {
        case row(String)
        case working
    }

    private struct TranscriptRevision: Equatable {
        let agentID: UUID
        let lastItemID: String?
        let target: TranscriptAnchor?
    }

    private struct DraftMention {
        let recipientID: UUID
        let token: String

        func isPresent(in text: String) -> Bool {
            let escaped = NSRegularExpression.escapedPattern(for: token)
            return text.range(of: #"(?<![\p{L}\p{N}\p{M}_@])"# + escaped + #"(?![\p{L}\p{N}\p{M}_-])"#,
                              options: .regularExpression) != nil
        }
    }

    private struct HandoffRequest: Identifiable {
        let id = UUID()
        let computer: CloudComputer
        let prompt: String
        let suggestedName: String
    }

    private static let nearBottom: CGFloat = 40

    var body: some View {
        chat
            .task(id: "\(agent.id)-\(model.harness.rawValue)-\(model.saiKeyRevision)") {
                if model.harness == .sai { await model.refreshSai() }
            }
            .task(id: model.shouldCheckOllamaForChat ? agent.id : nil) {
                if model.shouldCheckOllamaForChat { await model.refreshOllama() }
            }
            .task(id: model.provider == .openRouter) {
                if model.provider == .openRouter { await model.refreshOpenRouterModels() }
            }
            .task(id: accountSelection) {
                if accountSelection != nil { await model.refreshAccountStatus() }
            }
            .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
                guard accountSelection != nil else { return }
                switch model.accountStatus {
                case .awaitingSignIn, .awaitingBrowserApproval:
                    Task { await model.refreshAccountStatus() }
                default:
                    break
                }
            }
            .sheet(isPresented: $showsOllamaCatalog) {
                OllamaCatalogView(selection: $model.agentModel)
            }
            .sheet(isPresented: $showsBoxSignIn) { BoxSignInSheet(claimsComputer: true) }
            .sheet(item: $handoff) { request in
                NewAgentSheet(.handoff(prompt: request.prompt, computer: request.computer,
                                       suggestedName: request.suggestedName))
            }
            .sheet(isPresented: $showsOpenRouterCatalog) {
                OpenRouterCatalogView(selection: $model.openRouterModel)
            }
            .sheet(isPresented: $showsOpenRouterSettings) {
                VStack(spacing: 0) {
                    Form { OpenRouterSettings() }.formStyle(.grouped)
                    Divider()
                    HStack {
                        Spacer()
                        Button("Done") { showsOpenRouterSettings = false }.keyboardShortcut(.defaultAction)
                    }
                    .padding(12)
                }
                .frame(width: 520, height: 420)
            }
            .sheet(isPresented: $showsCustomModelSettings) {
                VStack(spacing: 0) {
                    Form { OpenAICompatibleSettings() }.formStyle(.grouped)
                    Divider()
                    HStack {
                        Spacer()
                        Button("Done") { showsCustomModelSettings = false }.keyboardShortcut(.defaultAction)
                    }
                    .padding(12)
                }
                .frame(width: 520, height: 400)
            }
            .sheet(isPresented: $showsAccountModelCatalog) {
                AccountModelCatalogSheet(route: AppModel.AccountRoute(agent.config), selection: $model.accountModel,
                                           thinkingLevel: $model.accountThinkingLevel)
            }
            .sheet(item: $newTask) { message in
                let requestID = agent.individualTaskIndex.requestID(for: message)
                let request = agent.items.first { IndividualTaskTranscript.messageID(for: $0.id) == requestID }
                let title = GroupChatTaskRecognition.cleanTitle(request?.text ?? message.text)
                let suggestedTitle = title.isEmpty ? TaskChatReply.preview(of: message, limit: 100) : title
                GroupChatTaskTitleSheet(title: "Create task", value: suggestedTitle) { title in
                    guard let id = agent.createIndividualTask(title, from: message) else { return false }
                    openTask(id)
                    return true
                }
            }
            .fileImporter(isPresented: $showsAttachmentPicker, allowedContentTypes: [.data],
                          allowsMultipleSelection: true, onCompletion: attachPickedFiles)
            .onChange(of: actionItem?.id) { _, itemID in
                if itemID != nil { composerFocused = true }
            }
            .onChange(of: discoveryRequest) {
                if !draft.wrappedValue.contains(ActionItem.discoveryRequest) {
                    draft.wrappedValue += (draft.wrappedValue.isEmpty ? "" : "\n\n") + ActionItem.discoveryRequest
                }
                composerFocused = true
            }
            .onChange(of: agent.id) {
                highlightedMentionID = nil
                dismissesMentionSuggestions = false
                handoff = nil
                showsBoxSignIn = false
            }
            .onChange(of: model.agents.map(\.handoffConversationID)) { _, conversations in
                attachmentDrafts = attachmentDrafts.filter { conversations.contains($0.key) }
            }
    }

    private var accountSelection: String? {
        guard model.harness != .sai, model.provider.usesAccount, model.accountComputerReady else { return nil }
        return "\(agent.id)-\(model.provider.rawValue)"
    }

    private var needsAccountSignIn: Bool {
        guard accountSelection != nil else { return false }
        if case .connected = model.accountStatus { return false }
        return true
    }

    private var chat: some View {
        let suggestions = mentionSuggestions
        return VStack(spacing: 0) {
            topBar
            transcript
            if let banner = computerBanner {
                banner
                    .frame(maxWidth: 820)
                    .padding(.horizontal, 24).padding(.top, 8)
            }
            if model.shouldCheckOllamaForChat, !model.hasAgentModel {
                VStack(alignment: .leading, spacing: 8) {
                    OllamaModelSetup(name: model.agentModel)
                }
                .padding(12)
                .frame(maxWidth: 820, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 14).fill(Theme.bubble))
                .padding(.horizontal, 24).padding(.top, 8)
            }
            if needsAccountSignIn {
                HarnessAccountSetup()
                    .padding(12)
                    .frame(maxWidth: 820, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: 14).fill(Theme.bubble))
                    .padding(.horizontal, 24).padding(.top, 8)
            }
            VStack(spacing: 4) {
                if !agent.queuedFollowUps.isEmpty { queuedFollowUps }
                if !suggestions.isEmpty { mentionPicker(suggestions) }
                composer(suggestions: suggestions)
            }
            .frame(maxWidth: 820)
            .padding(.horizontal, 24).padding(.bottom, 16).padding(.top, 8)
        }
        .environment(\.requestEmailSend) { _, draft in
            if let error = model.requestEmailSend(draft, to: agent) { return error }
            followsLatest = true
            return nil
        }
        .onDrop(of: [.fileURL, .image], isTargeted: $isFileDropTargeted, perform: acceptFileDrop)
    }

    private var transcript: some View {
        let transcript = transcriptCache.read(agent)
        let rows = transcript.rows
        let editableEmailDraftID = transcript.editableEmailDraftID
        let activityAtEnd: Bool
        if let last = rows.last, last.isCurrentTurn, case .activity = last.content {
            activityAtEnd = true
        } else {
            activityAtEnd = false
        }
        let showsWorking = agent.isRunning && agent.pendingActionItems.isEmpty
        let showsWorkingRow = showsWorking && !activityAtEnd
        let target: TranscriptAnchor? = showsWorkingRow ? .working : rows.last.map { .row($0.id) }
        let revision = TranscriptRevision(agentID: agent.id, lastItemID: transcript.lastItem?.id, target: target)
        return ScrollViewReader { proxy in
            ScrollView {
                VStack(spacing: 0) {
                    LazyVStack(alignment: .leading, spacing: 12) {
                        if rows.isEmpty { emptyState }
                        ForEach(rows) { row in
                            ChatTranscriptRow(row: row, isRunning: agent.isRunning,
                                              showsWorking: showsWorking && activityAtEnd && row.id == rows.last?.id,
                                              onHandoffDecision: agent.decideHandoff,
                                              isEmailDraftEditable: row.id == editableEmailDraftID,
                                              preparesMarkdownInBackground: row.id == transcript.lastItem?.id,
                                              generatedURL: { url in
                                                  let turn = IndividualTaskTranscript(agent, endingAt: row.id)
                                                  let id = IndividualTaskTranscript.messageID(for: row.id)
                                                  guard let location = turn.locations[id] else { return nil }
                                                  return taskChats.taskFileURL(url, location: location)
                                              })
                                .contextMenu {
                                    if let message = IndividualTaskTranscript(agent, endingAt: row.id).messages.last {
                                        ChatTaskMessageMenu(index: agent.individualTaskIndex, message: message,
                                            moveToTask: agent.moveIndividualMessage,
                                            createTask: { newTask = message }, openTask: openTask)
                                    }
                                }
                                .background {
                                    if row.id == rows.last?.id && !resizingTranscript {
                                        Color.clear.onGeometryChange(for: CGFloat.self) { $0.size.height } action: { _ in
                                            if followsLatest { scrollToLatest(proxy, target: target) }
                                        }
                                    }
                                }
                                .id(TranscriptAnchor.row(row.id))
                        }
                        if showsWorkingRow {
                            HStack(spacing: 8) {
                                ProgressView().controlSize(.small)
                                Text("Working…").foregroundStyle(.secondary)
                            }
                            .padding(.horizontal, 4).padding(.vertical, 6)
                            .id(TranscriptAnchor.working)
                        }
                    }
                    .padding(.horizontal, 24).padding(.vertical, 16)
                    .transcriptWidth(resizing: $resizingTranscript)
                    .frame(maxWidth: 820, alignment: .leading)
                    .frame(maxWidth: .infinity)
                }
                .background(TranscriptScrollObserver { scrollView in
                    if let document = scrollView.documentView {
                        followsLatest = document.bounds.maxY - scrollView.contentView.bounds.maxY <= Self.nearBottom
                    }
                })
                .onChange(of: resizingTranscript) {
                    if !resizingTranscript && followsLatest { scrollToLatest(proxy, target: target) }
                }
                .onGeometryChange(for: CGSize?.self) { geometry in
                    geometry.bounds(of: NamedCoordinateSpace.scrollView(axis: .vertical))?.size
                } action: { size in
                    if !resizingTranscript, let size, size.height > 0 { trackViewport(size, proxy: proxy, target: target) }
                }
            }
            .overlay(alignment: .bottom) {
                Group {
                    if !followsLatest, revision.lastItemID != nil {
                        CircleButton(systemImage: "arrow.down", help: "Jump to latest message") {
                            followsLatest = true
                            withAnimation(reduceMotion ? nil : .spring(response: 0.3, dampingFraction: 0.88)) {
                                scrollToLatest(proxy, target: target)
                            }
                        }
                        .accessibilityLabel("Jump to latest message")
                        .padding(.bottom, 8)
                        .transition(.opacity)
                    }
                }
                .animation(reduceMotion ? nil : .easeInOut(duration: 0.16), value: followsLatest)
            }
            .onChange(of: revision.agentID) {
                followsLatest = true
            }
            .onChange(of: agent.chatItemRequest) { _, request in
                guard let request else { return }
                followsLatest = false
                withAnimation(reduceMotion ? nil : .spring(response: 0.3, dampingFraction: 0.88)) {
                    proxy.scrollTo(TranscriptAnchor.row(request.itemID), anchor: .top)
                }
            }
            .task(id: revision) {
                await Task.yield()
                guard !Task.isCancelled, followsLatest, revision.lastItemID != nil else { return }
                scrollToLatest(proxy, target: target)
            }
        }
    }

    private func openTask(_ id: UUID) {
        selectedTask = id
        showTasks()
    }

    private func scrollToLatest(_ proxy: ScrollViewProxy, target: TranscriptAnchor?) {
        // Target a rendered row so an estimate of earlier Markdown heights cannot hide the newest message.
        if let target { proxy.scrollTo(target, anchor: .bottom) }
    }

    private func trackViewport(_ size: CGSize, proxy: ScrollViewProxy, target: TranscriptAnchor?) {
        let previous = transcriptViewport
        transcriptViewport = size
        // Follow window and split-pane resizing without reacting to lazy content estimates.
        if followsLatest, let previous, previous != size {
            Task { @MainActor in
                await Task.yield()
                guard followsLatest, transcriptViewport == size else { return }
                scrollToLatest(proxy, target: target)
            }
        }
    }

    // MARK: Top bar

    private var topBar: some View {
        HStack(spacing: 8) {
            // Centred while there is room; slides left rather than under the Computer button.
            WindowHeaderSpace(minWidth: 16)
            ViewThatFits(in: .horizontal) {
                headerMenus(modelName: "\(model.harness.displayName) · \(headerModelName)")
                    .fixedSize(horizontal: true, vertical: false)
                headerMenus(modelName: headerModelName)
                    .fixedSize(horizontal: true, vertical: false)
                headerMenus(modelName: headerModelName, compact: true)
            }
            .layoutPriority(1)
            WindowHeaderSpace(minWidth: 8)
            HStack {
                if model.privacy == .thisMac {
                    CircleButton(systemImage: "pip", help: "Show floating chat") {
                        model.showMacTurnPanel(for: agent)
                    }
                }
                if !showsSidebar { sidebarControls }
            }
            .fixedSize()
            .padding(.trailing, 16)
        }
        .frame(height: Theme.titleBarHeight)
    }

    private var headerModelName: String {
        let identifier = model.activeModel
        if model.harness == .sai, let name = model.selectedSaiModels.first(where: { $0.id == identifier })?.name {
            return name
        }
        if model.provider == .openRouter, let name = model.openRouterModels.first(where: { $0.id == identifier })?.name,
           name != identifier {
            return name.split(separator: ":", maxSplits: 1).last?.trimmingCharacters(in: .whitespaces) ?? name
        }
        return identifier.split(separator: "/").last.map(String.init) ?? identifier
    }

    private func headerMenus(modelName: String, compact: Bool = false) -> some View {
        HStack(spacing: 8) {
            modelPill(title: modelName, compact: compact).layoutPriority(1)
            approvalMenu(compact: compact).fixedSize()
            if hasTaskToOffload { offloadMenu(compact: compact).fixedSize() }
        }
    }

    private func approvalMenu(compact: Bool) -> some View {
        let scope = if model.privacy.usesLocalComputer {
            "Controls whether to confirm before starting a sandbox run."
        } else if model.harness == .sai {
            "Applies when a new Sai task starts."
        } else if model.computer == .box {
            "Controls whether to confirm before starting a task."
        } else {
            "Controls whether to ask before Mac actions."
        }
        return ChatApprovalMenu(selection: agent.autoApproveActions, scope: scope, compact: compact,
                                onSelect: agent.setAutoApproveActions)
        .disabled(agent.isStopping)
    }

    private var hasTaskToOffload: Bool {
        agent.config.privacy != .remote && agent.items.contains { $0.kind == .user }
    }

    private func offloadMenu(compact: Bool) -> some View {
        Menu {
            Button("Continue in Sai…") { beginHandoff(.sai) }
            Button("Continue in Simular Box…") { beginHandoff(.box) }
        } label: {
            ChatHeaderMenuLabel(title: compact ? nil : "Continue in cloud", icon: "icloud.and.arrow.up", compact: compact)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .modifier(ChatButtonHover())
        .disabled(agent.isStopping)
        .accessibilityLabel("Continue in cloud")
        .help("Continue this task on Sai or Simular Box")
    }

    /// Picks the harness, provider and model for the next message.
    private func modelPill(title: String, compact: Bool) -> some View {
        Menu {
            Section("Harness") {
                ForEach(Harness.allowed(in: model.privacy, computer: model.computer)) { choice in
                    Button { model.harness = choice } label: {
                        if choice == model.harness { Label(choice.displayName, systemImage: "checkmark") } else { Text(choice.displayName) }
                    }
                }
            }
            if model.harness == .sai {
                Section("Sai computer") {
                    ForEach(model.selectedSaiMachines) { machine in
                        Button { model.saiMachine = machine.id } label: {
                            let name = machine.name + (machine.online ? "" : " (offline)")
                            if machine.id == model.saiMachine { Label(name, systemImage: "checkmark") } else { Text(name) }
                        }
                    }
                    if model.selectedSaiMachines.isEmpty { Text(model.hasSelectedSaiKey ? "No Sai computers" : "Add your Sai key in Settings") }
                }
                Section("Sai model · relative credit cost") {
                    ForEach(model.selectedSaiModels.filter(\.allowed)) { choice in
                        Button { model.saiModel = choice.id } label: {
                            let title = choice.optionTitle()
                            if choice.id == model.saiModel { Label(title, systemImage: "checkmark") } else { Text(title) }
                        }
                    }
                }
            }
            if model.harness != .sai {
                Section("Provider") {
                    if model.availableProviders.count == 1 {
                        Text(model.provider.displayName)
                    } else {
                        ForEach(model.availableProviders) { choice in
                            Button {
                                model.provider = choice
                                if model.provider.usesOpenAICompatibleProxy, !model.hasCustomModelKey {
                                    showsCustomModelSettings = true
                                }
                            } label: {
                                if choice == model.provider { Label(choice.displayName, systemImage: "checkmark") } else { Text(choice.displayName) }
                            }
                        }
                    }
                }
                Section("Model") {
                    if model.provider == .ollama {
                        ForEach(model.modelChoices, id: \.self) { name in
                            Button { model.agentModel = name } label: {
                                let title = model.ollamaOptionTitle(name)
                                if name == model.agentModel { Label(title, systemImage: "checkmark") } else { Text(title) }
                            }
                        }
                        Button("Browse Ollama models…") { showsOllamaCatalog = true }
                        Button("Refresh model list") { Task { await model.refreshOllama() } }
                    } else if model.provider == .openRouter {
                        Button("Browse OpenRouter models…") { showsOpenRouterCatalog = true }
                        ForEach(openRouterChoices, id: \.self) { name in
                            Button { model.openRouterModel = name } label: {
                                let title = model.openRouterOptionTitle(name)
                                if name == model.openRouterModel { Label(title, systemImage: "checkmark") } else { Text(title) }
                            }
                        }
                        Button("OpenRouter settings…") { showsOpenRouterSettings = true }
                        Toggle("Request Zero Data Retention (ZDR)", isOn: $model.openRouterRequiresZDR)
                    } else if model.provider.usesOpenAICompatibleProxy {
                        if let custom = model.customModel { Text(custom.model) }
                        Button("Configure connection…") { showsCustomModelSettings = true }
                    } else if let notice = model.provider.accountDataNotice {
                        Button("\(model.harness.displayName) model and thinking…") {
                            showsAccountModelCatalog = true
                        }
                        if let billing = model.provider.accountBillingLabel { Text(billing) }
                        Text(notice)
                    }
                }
            }
        } label: {
            ChatHeaderMenuLabel(title: title, icon: model.privacy.location.symbol, compact: compact)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .modifier(ChatButtonHover())
        .disabled(agent.isRunning)
        .accessibilityLabel("Model")
        .accessibilityValue("\(model.harness.displayName) · \(model.activeModel)")
        .help("\(model.harness.displayName) · \(model.activeModel)\(agent.isRunning ? "\nSwitch after this answer" : "")")
    }

    /// The suggested OpenRouter models, plus the current one if it was picked in Settings.
    private var openRouterChoices: [String] {
        OpenRouter.suggested.contains(model.openRouterModel)
            ? OpenRouter.suggested : [model.openRouterModel] + OpenRouter.suggested
    }

    // MARK: Computer state, inline

    /// Shows the local computer's status and available controls above the composer.
    private var computerBanner: AnyView? {
        if model.defaultBoxAgent === agent, !model.hasSelectedBoxKey {
            return AnyView(bannerRow(symbol: "cloud", text: "Your Box is privately owned by you.") {
                Button(model.boxNeedsReconnect ? "Reconnect Simular Box" : "Sign in to claim your cloud computer") {
                    showsBoxSignIn = true
                }
                .buttonStyle(.borderedProminent)
            })
        }
        guard model.agent.config.usesLocalComputer else { return nil }
        if model.isSavingSandbox {
            return AnyView(bannerRow(symbol: nil, text: "Saving sandbox…") { EmptyView() })
        }
        switch model.phase {
        case .ready:
            return nil
        case .stopped:
            if model.hasSavedSandbox {
                return AnyView(bannerRow(symbol: "pause.circle", text: "Sandbox saved") {
                    Button("Resume") { Task { await model.start() } }
                        .buttonStyle(.borderedProminent).tint(Theme.accent)
                })
            }
            return AnyView(MemoryBanner())
        case let .preparing(step):
            if case let .downloadingDebian(progress) = step {
                return AnyView(downloadBanner(label: step.label, progress: progress))
            }
            return AnyView(bannerRow(symbol: nil, text: step.label) { EmptyView() })
        case let .booting(step):
            return AnyView(bannerRow(symbol: nil, text: step) { EmptyView() })
        case .stopping:
            return AnyView(bannerRow(symbol: nil, text: model.status.label) { EmptyView() })
        case let .failed(message):
            return AnyView(VStack(alignment: .trailing, spacing: 6) {
                bannerRow(symbol: "exclamationmark.triangle", text: message) {
                    if !model.files.isPrepared {
                        Button("Try again") { Task { await model.prepareAndStartSandbox() } }
                    } else if model.vm.machine != nil, model.vm.state != .running {
                        Button("Turn off") { Task { await model.stop() } }
                    } else {
                        let title = model.hasSavedSandbox ? "Resume" : model.vm.state == .running ? "Try again" : "Turn on"
                        Button(title) { Task { await model.start() } }
                    }
                }
                if model.hasSavedSandbox, model.vm.machine == nil {
                    DiscardSavedSandboxButton().padding(.trailing, 14)
                }
            })
        case .needsSetup:
            return AnyView(bannerRow(symbol: "gearshape", text: "Set up the sandbox to chat.") {
                Button("Set up") { Task { await model.prepareAndStartSandbox() } }
                    .buttonStyle(.borderedProminent).tint(Theme.accent)
            })
        }
    }

    private func downloadBanner(label: String, progress: Double?) -> some View {
        DownloadProgressView(label: label, progress: progress)
            .padding(.horizontal, 14).padding(.vertical, 10)
            .background(RoundedRectangle(cornerRadius: 14).fill(Theme.bubble))
    }

    private func bannerRow<Action: View>(symbol: String?, text: String, @ViewBuilder action: () -> Action) -> some View {
        HStack(spacing: 10) {
            if let symbol { Image(systemName: symbol).foregroundStyle(.secondary) } else { ProgressView().controlSize(.small) }
            Text(text).font(.callout).foregroundStyle(.secondary).lineLimit(2)
            Spacer(minLength: 8)
            action()
        }
        .padding(.horizontal, 14).padding(.vertical, 10)
        .background(RoundedRectangle(cornerRadius: 14).fill(Theme.bubble))
    }

    private func beginHandoff(_ computer: CloudComputer) {
        guard hasTaskToOffload, !agent.isStopping else { return }
        handoff = HandoffRequest(
            computer: computer,
            prompt: handoffBrief,
            suggestedName: "\(agent.config.name) · \(computer == .sai ? "Sai" : "Box")"
        )
    }

    private var handoffBrief: String {
        let user = agent.items.last(where: { item in
            if case .user = item.kind { return true }
            return false
        })?.text.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var progress: [String] = []
        for item in agent.items.suffix(8) {
            switch item.kind {
            case .agent, .notice:
                let text = item.text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty { progress.append(text) }
            default:
                continue
            }
        }
        var parts = ["You are continuing a task from Agent S on my Mac."]
        if !user.isEmpty { parts.append("Original request:\n\(user)") }
        if !progress.isEmpty {
            parts.append("Progress from the Mac chat:\n" + progress.suffix(4).joined(separator: "\n\n"))
        }
        parts.append("Continue the task from here. If you need something from me, ask.")
        return String(parts.joined(separator: "\n\n").prefix(4000))
    }

    // MARK: Composer

    private var draft: Binding<String> {
        let id = agent.id
        return Binding(get: { drafts[id, default: ""] }, set: { text in
            guard drafts[id, default: ""] != text else { return }
            drafts[id] = text
            if let mention = draftMentions[id], !mention.isPresent(in: text) {
                draftMentions[id] = nil
            }
            highlightedMentionID = nil
            dismissesMentionSuggestions = false
        })
    }

    private var hasDraft: Bool {
        !draft.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var attachmentDraft: ComposerAttachmentDraft { attachmentDrafts[agent.handoffConversationID] ?? ComposerAttachmentDraft() }

    private var supportsAttachments: Bool { model.canAttachFiles(to: agent) }

    private var canSend: Bool {
        guard !agent.isStopping, attachmentDraft.pendingDrops == 0 else { return false }
        if !attachmentDraft.files.isEmpty {
            return supportsAttachments && !agent.isRunning && !agent.isSendingSteering && model.canChat
                && draftMentions[agent.id] == nil
        }
        return hasDraft &&
            (draftMentions[agent.id] != nil || agent.isRunning || (model.canChat && !agent.isSendingSteering))
    }

    private func attachPickedFiles(_ result: Result<[URL], Error>) {
        guard let conversation = attachmentPickerConversation else { return }
        attachmentPickerConversation = nil
        guard model.agents.contains(where: { $0.handoffConversationID == conversation }) else { return }
        var draft = attachmentDrafts[conversation] ?? ComposerAttachmentDraft()
        switch result {
        case .success(let urls):
            draft.error = nil
            for url in urls where url.isFileURL { draft.append(ComposerFile(url: url)) }
        case .failure(let error):
            draft.error = "Couldn’t attach files. \(error.localizedDescription)"
        }
        attachmentDrafts[conversation] = draft
        if model.agent.handoffConversationID == conversation { composerFocused = true }
    }

    private func pasteImages() -> Bool {
        guard supportsAttachments else { return false }
        let conversation = agent.handoffConversationID
        var draft = attachmentDraft
        guard draft.appendClipboardImages() else { return false }
        attachmentDrafts[conversation] = draft
        return true
    }

    private func acceptFileDrop(_ providers: [NSItemProvider]) -> Bool {
        guard supportsAttachments, attachmentDraft.pendingDrops == 0 else { return false }
        let files = providers.filter(ComposerFile.accepts)
        guard !files.isEmpty else { return false }
        let conversation = agent.handoffConversationID
        attachmentDrafts[conversation, default: ComposerAttachmentDraft()].pendingDrops = files.count
        attachmentDrafts[conversation]?.error = nil
        for item in files {
            ComposerFile.load(from: item) { file in
                Task { @MainActor in finishFileDrop(file, in: conversation) }
            }
        }
        return true
    }

    private func finishFileDrop(_ file: ComposerFile?, in conversation: UUID) {
        guard var draft = attachmentDrafts[conversation], draft.pendingDrops > 0,
              model.agents.contains(where: { $0.handoffConversationID == conversation }) else { return }
        if let file { draft.append(file) }
        else { draft.error = "Couldn’t attach one or more dropped files." }
        draft.pendingDrops -= 1
        attachmentDrafts[conversation] = draft
        if draft.pendingDrops == 0, model.agent.handoffConversationID == conversation { composerFocused = true }
    }

    private func removeAttachment(_ file: ComposerFile) {
        let conversation = agent.handoffConversationID
        attachmentDrafts[conversation]?.files.removeAll { $0.id == file.id }
        attachmentDrafts[conversation]?.error = nil
        composerFocused = true
    }

    private var attachmentFeedback: String? {
        if !attachmentDraft.files.isEmpty {
            if draftMentions[agent.id] != nil { return "Remove the attachments or the agent mention to continue." }
            if agent.isRunning { return "Send attachments when the current task finishes." }
            if !supportsAttachments { return "This agent can’t receive file attachments." }
        }
        return attachmentDraft.error
    }

    private func mentionRange(in text: String) -> Range<String.Index>? {
        guard let start = text.lastIndex(of: "@") else { return nil }
        if start > text.startIndex {
            let before = text[text.index(before: start)]
            guard before.isWhitespace || before == "(" || before == "[" || before == "\"" else { return nil }
        }
        let query = text[text.index(after: start)...]
        guard !query.contains(where: \.isNewline) else { return nil }
        return start..<text.endIndex
    }

    private var mentionSuggestions: [AgentSession] {
        let text = draft.wrappedValue
        guard composerFocused, draftMentions[agent.id] == nil, !dismissesMentionSuggestions,
              let range = mentionRange(in: text) else { return [] }
        let query = String(text[range].dropFirst())
        return model.agents.filter {
            $0.id != agent.id && (query.isEmpty || $0.config.name.localizedCaseInsensitiveContains(query))
        }
    }

    private func mentionPicker(_ suggestions: [AgentSession]) -> some View {
        let highlightedID = highlightedMentionID ?? suggestions.first?.id
        return ScrollViewReader { proxy in
            ScrollView {
                VStack(spacing: 2) {
                    ForEach(suggestions) { recipient in
                        Button { chooseMention(recipient) } label: {
                            HStack(spacing: 8) {
                                AgentAvatar(config: recipient.config, size: 22).accessibilityHidden(true)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(verbatim: recipient.config.name).font(.callout.weight(.medium))
                                    Text(model.memoryRoute(for: recipient).displayName)
                                        .font(.caption).foregroundStyle(.secondary)
                                }
                                .lineLimit(1)
                                Spacer(minLength: 0)
                            }
                            .padding(.horizontal, 8).padding(.vertical, 4)
                            .background(recipient.id == highlightedID ? Theme.bubble : .clear,
                                        in: RoundedRectangle(cornerRadius: 6))
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .id(recipient.id)
                    }
                }
                .padding(4)
            }
            .frame(height: CGFloat(min(suggestions.count, 4)) * 42 + 8)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(Theme.hairline))
            .onChange(of: highlightedMentionID) { _, id in
                if let id { proxy.scrollTo(id) }
            }
        }
    }

    private func chooseMention(_ recipient: AgentSession) {
        var text = draft.wrappedValue
        guard let range = mentionRange(in: text) else { return }
        let mention = DraftMention(recipientID: recipient.id, token: "@\(recipient.config.name)")
        text.replaceSubrange(range, with: mention.token + " ")
        draft.wrappedValue = text
        draftMentions[agent.id] = mention
        composerFocused = true
    }

    private func moveMention(by offset: Int, in suggestions: [AgentSession]) -> KeyPress.Result {
        guard !suggestions.isEmpty else { return .ignored }
        let index = suggestions.firstIndex { $0.id == highlightedMentionID } ?? 0
        let next = min(max(index + offset, 0), suggestions.count - 1)
        highlightedMentionID = suggestions[next].id
        return .handled
    }

    private var queuedFollowUps: some View {
        let remaining = agent.queuedFollowUps.dropFirst()
        let rows = ForEach(remaining) { queuedFollowUpRow($0) }
        return VStack(alignment: .leading, spacing: 0) {
            if let next = agent.queuedFollowUps.first { queuedFollowUpRow(next, isNext: true) }
            if remaining.count > 2 {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) { rows }
                }
                .frame(height: 2 * followUpRowHeight)
            } else {
                rows
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 4)
        .background(RoundedRectangle(cornerRadius: 12).fill(Theme.bubble))
    }

    private func queuedFollowUpRow(_ followUp: AgentSession.QueuedFollowUp, isNext: Bool = false) -> some View {
        let sending = agent.steeringFollowUpID == followUp.id
        let stopping = agent.forcedFollowUpID == followUp.id
        let status = if sending { "Steering…" }
            else if stopping { "Stopping…" }
            else if agent.followUpsPaused { "Paused" }
            else if agent.waitingForSteering(followUp) { "Waiting to steer" }
            else { "Next turn" }
        return HStack(spacing: 8) {
            if isNext || sending || stopping {
                Label(status, systemImage: agent.followUpsPaused && !sending && !stopping ? "pause.circle" : "clock")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize()
            }
            Text(verbatim: followUp.text)
                .font(.callout).lineLimit(1)
                .frame(maxWidth: .infinity, alignment: .leading)
                .help(followUp.text)
            if agent.isRunning, !agent.isStopping, !sending {
                Button("Stop & send") { model.forceQueuedFollowUp(followUp, for: agent) }
                    .buttonStyle(.borderless)
                    .font(.caption)
                    .fixedSize()
                    .disabled(!model.canForceQueuedFollowUp(followUp, for: agent))
                    .help("Stop this turn and send this follow-up once it has stopped")
            } else if isNext, agent.followUpsPaused, !stopping, !sending {
                Button("Send next") { model.sendQueuedFollowUp(for: agent) }
                    .buttonStyle(.borderless)
                    .font(.caption)
                    .fixedSize()
                    .disabled(!model.canSendQueuedFollowUp(for: agent))
                    .help("Send the first queued follow-up")
            }
            Button { agent.removeQueuedFollowUp(followUp.id) } label: {
                Image(systemName: "xmark").font(.caption2.weight(.semibold))
                    .frame(width: 22, height: 22)
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .disabled(sending)
            .accessibilityLabel("Remove queued follow-up")
            .help("Remove queued follow-up")
        }
        .frame(height: followUpRowHeight)
    }

    private func composer(suggestions: [AgentSession]) -> some View {
        let hasAttachments = !attachmentDraft.files.isEmpty
        let isImporting = attachmentDraft.pendingDrops > 0
        let isDropTarget = isFileDropTargeted && supportsAttachments && !isImporting
        let stopsTurn = agent.isRunning && (!hasDraft || ((hasAttachments || isImporting) && suggestions.isEmpty))
        let submissionLabel = if !suggestions.isEmpty { "Select agent mention" }
            else if draftMentions[agent.id] != nil { "Draft agent handoff" }
            else if !agent.isRunning { "Send" }
            else if agent.supportsSteering { "Steer the current turn" }
            else { "Queue follow-up" }
        let stopLabel = agent.forcedFollowUpID == nil ? "Stop" : "Cancel follow-up after stopping"
        let actionSymbol = stopsTurn ? "stop.fill" : "arrow.up"
        let choosingMention = hasAttachments && !suggestions.isEmpty && !agent.isStopping
        let actionEnabled = canSend || choosingMention || (stopsTurn && (!agent.isStopping || agent.forcedFollowUpID != nil))
        return VStack(alignment: .leading, spacing: 4) {
            if let actionItem {
                ActionItemAttachment(item: actionItem) { self.actionItem = nil }
            }
            attachmentDraftDetails
            HStack(alignment: .top, spacing: 10) {
                if supportsAttachments { attachmentButton.disabled(isImporting) }
                HStack(alignment: .bottom, spacing: 10) {
                    TextField(placeholder, text: draft, axis: .vertical)
                        .textFieldStyle(.plain)
                        .font(.body)
                        .lineLimit(1...6)
                        .focused($composerFocused)
                        .onSubmit { submit(suggestions: suggestions) }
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
                            dismissesMentionSuggestions = true
                            highlightedMentionID = nil
                            return .handled
                        }
                        .disabled(!model.canChat && !agent.isRunning && !agent.config.usesLocalComputer)
                        .background(ComposerKeyboardShortcuts(isEnabled: composerFocused,
                                                               pasteImages: pasteImages))
                        .padding(.vertical, 9)
                    roundButton(actionSymbol, help: stopsTurn ? stopLabel : submissionLabel) {
                        if stopsTurn { agent.stop() }
                        else { submit(suggestions: suggestions) }
                    }
                    .keyboardShortcut(stopsTurn ? nil : KeyboardShortcut(.return, modifiers: .command))
                    .disabled(!actionEnabled)
                    .opacity(actionEnabled ? 1 : 0.4)
                }
            }
            .padding(.leading, supportsAttachments ? 8 : 18)
            .padding(.trailing, 6)
        }
        .padding(.vertical, 6)
        .background(RoundedRectangle(cornerRadius: 24).fill(Theme.card))
        .overlay {
            RoundedRectangle(cornerRadius: 24)
                .strokeBorder(isDropTarget ? Theme.accent : Theme.hairline, lineWidth: isDropTarget ? 2 : 1)
                .allowsHitTesting(false)
        }
    }

    @ViewBuilder private var attachmentDraftDetails: some View {
        if !attachmentDraft.files.isEmpty {
            ScrollView(.horizontal) {
                HStack(alignment: .bottom, spacing: 6) {
                    ForEach(attachmentDraft.files) { file in
                        ChatAttachmentPreview(file: file) { removeAttachment(file) }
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
        } else if let attachmentFeedback {
            Text(attachmentFeedback)
                .font(.caption)
                .foregroundStyle(.secondary)
                .padding(.horizontal, 14)
        } else if AppModel.canReceiveLocalFileReferences(agent.config), attachmentDraft.hasOversizedFiles {
            Text("Files over 25 MB are shared by path. Keep them in place while the agent works.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .padding(.horizontal, 14)
        }
    }

    private var attachmentButton: some View {
        Button {
            attachmentPickerConversation = agent.handoffConversationID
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
        .accessibilityLabel("Attach files")
        .help("Attach files")
    }

    private func roundButton(_ systemImage: String, help: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.system(size: 14, weight: .bold))
                .foregroundStyle(Theme.onAccent)
                .frame(width: 34, height: 34)
                .background(Circle().fill(Theme.accent))
        }
        .buttonStyle(.plain)
        .modifier(ChatButtonHover(tint: Theme.onAccent.opacity(0.16)))
        .accessibilityLabel(help)
        .help(help)
    }

    private var placeholder: String {
        if agent.isStopping { return "Stopping the current turn…" }
        if agent.isRunning {
            return agent.supportsSteering ? "Steer the current turn…" : "Queue a follow-up…"
        }
        return model.chatBlocker ?? (model.harness == .sai
            ? "Ask \(model.agent.config.name) to do something on \(model.saiMachineName)…"
            : model.computer == .box ? "Ask \(model.agent.config.name) to do something on your Simular Box…" : "Ask \(model.agent.config.name) to do something on its computer…")
    }

    /// Helps set up the selected agent's computer and provider.
    @ViewBuilder private var emptyState: some View {
        VStack(spacing: 12) {
            if model.harness == .sai {
                Text("Sai works on your Sai computer").font(.title3.weight(.medium))
                Text("All in one: Sai's agent, model and cloud computer. Nothing runs on this Mac.")
                    .foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 420)
                if !model.hasSelectedSaiKey {
                    if agent.config.endpoint == nil {
                        Form { KeySetup.sai(model) }.formStyle(.grouped).frame(maxWidth: 480, maxHeight: 200)
                    } else {
                        Text("Add the endpoint key in this agent’s settings.").foregroundStyle(.secondary)
                    }
                } else if model.selectedSaiMachines.isEmpty {
                    if let status = model.selectedSaiStatus {
                        Text(status).font(.callout).foregroundStyle(.red)
                    } else {
                        ProgressView("Finding your Sai computers…").controlSize(.small)
                    }
                    Button("Try again") { Task { await model.refreshSai() } }
                } else {
                    Picker("Computer", selection: $model.saiMachine) {
                        ForEach(model.selectedSaiMachines) { Text($0.name + ($0.online ? "" : " (offline)")).tag($0.id) }
                        if model.saiMachine.isEmpty { Text("Choose…").tag("") }
                    }
                    .frame(maxWidth: 320)
                }
            } else if model.privacy == .thisMac {
                Text("Works on this Mac").font(.title3.weight(.medium))
                Text("It uses your Mac’s apps, Terminal and files. Set its approval mode in the chat header.")
                    .foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 440)
                MacAccessList().frame(maxWidth: 480)
                if model.provider == .openRouter, !model.hasOpenRouterKey {
                    Form { KeySetup.openRouter(model) }.formStyle(.grouped).frame(maxWidth: 480, maxHeight: 200)
                }
            } else if model.computer == .box {
                Text("Working on your Simular Box").font(.title3.weight(.medium))
                Text("The agent runs in this app and uses only your box’s tools.")
                    .foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 420)
                if !model.hasSelectedBoxKey, agent.config.endpoint != nil {
                    Text("Add the endpoint key in this agent’s settings.").foregroundStyle(.secondary)
                }
                let needsBoxConnection = !model.hasSelectedBoxKey && agent.config.endpoint == nil && model.defaultBoxAgent !== agent
                if needsBoxConnection || (model.provider == .openRouter && !model.hasOpenRouterKey) {
                    Form {
                        if needsBoxConnection { BoxConnectionSettings() }
                        if model.provider == .openRouter, !model.hasOpenRouterKey { KeySetup.openRouter(model) }
                    }
                    .formStyle(.grouped).frame(maxWidth: 480, maxHeight: 260)
                }
            } else {
                let usesOpenRouter = model.provider == .openRouter
                Text(model.privacy.location.displayName).font(.title3.weight(.medium))
                Text(sandboxDescription)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 420)
                if agent.config.usesLocalComputer, model.canChat { sandboxStarterPrompts }
                if usesOpenRouter, !model.hasOpenRouterKey {
                    Form { KeySetup.openRouter(model) }.formStyle(.grouped).frame(maxWidth: 480, maxHeight: 200)
                }
            }
            if model.provider.usesOpenAICompatibleProxy, !model.hasCustomModelKey {
                Button("Configure model connection…") { showsCustomModelSettings = true }
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, agent.config.usesLocalComputer ? 24 : 80)
    }

    private var sandboxDescription: String {
        switch model.provider {
        case .openRouter: "The sandbox runs on this Mac. OpenRouter processes model requests."
        case .cerebras: "The sandbox runs on this Mac. Cerebras processes model requests."
        case .openAICompatible: "The sandbox runs on this Mac. Model requests go to your configured endpoint."
        default: "The agent works in a Linux VM on this Mac. Open the computer to watch or take over."
        }
    }

    private var sandboxStarterPrompts: some View {
        VStack(spacing: 6) {
            ForEach([
                "Open example.com and summarize the page.",
                "Compare the Moon and Mars Wikipedia pages in two tabs.",
                "Save a short checklist to ~/work/checklist.txt and open it in the sandbox browser.",
            ], id: \.self) { prompt in
                Button {
                    draft.wrappedValue = prompt
                    composerFocused = true
                } label: {
                    HStack(spacing: 8) {
                        Text(prompt).multilineTextAlignment(.leading)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Image(systemName: "arrow.turn.down.right")
                            .foregroundStyle(.secondary)
                            .accessibilityHidden(true)
                    }
                    .font(.callout)
                    .padding(.horizontal, 12).padding(.vertical, 8)
                    .background(RoundedRectangle(cornerRadius: 10).fill(Theme.bubble))
                }
                .buttonStyle(.plain)
                .help("Use this prompt as your draft")
                .accessibilityHint("Loads this prompt in the draft")
            }
        }
        .frame(maxWidth: 420)
    }

    private func submit(suggestions: [AgentSession]) {
        if let recipient = suggestions.first(where: { $0.id == highlightedMentionID }) ?? suggestions.first {
            chooseMention(recipient)
            return
        }
        guard canSend else { return }
        let session = agent
        let field = draft
        let original = field.wrappedValue
        let question = original.trimmingCharacters(in: .whitespacesAndNewlines)
        let text = actionItem?.discussionPrompt(question: question) ?? question
        if let mention = draftMentions[session.id] {
            followsLatest = true
            if model.startHandoff(text, from: session, to: mention.recipientID) {
                if field.wrappedValue == original { field.wrappedValue = "" }
                actionItem = nil
            }
            return
        }
        let wasRunning = session.isRunning
        let conversation = session.handoffConversationID
        let selectedURLs = attachmentDraft.files.map(\.url)
        let accepted = wasRunning ? model.queueFollowUp(text, for: session)
            : model.send(text, to: session, attachmentURLs: selectedURLs)
        if accepted {
            if field.wrappedValue == original { field.wrappedValue = "" }
            attachmentDrafts[conversation] = nil
            actionItem = nil
            if !wasRunning || session.supportsSteering { followsLatest = true }
        }
    }
}

struct ChatApprovalMenu: View {
    let selection: Bool?
    let scope: String
    let compact: Bool
    var filesystemNote: String? = nil
    let onSelect: (Bool) -> Void

    var body: some View {
        let autoApproves = selection == true
        let mode = selection.map { $0 ? "Auto approve" : "Ask for approval" }
        Menu {
            approvalOption("Ask for approval", autoApprove: false)
            approvalOption("Auto approve", autoApprove: true)
            if let filesystemNote {
                Divider()
                Text(filesystemNote)
            }
        } label: {
            ChatHeaderMenuLabel(title: compact ? nil : (mode ?? "Approvals"),
                                icon: autoApproves ? "checkmark.shield" : "shield", active: autoApproves, compact: compact)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .modifier(ChatButtonHover())
        .accessibilityLabel("Approvals")
        .accessibilityValue(mode ?? "Settings vary by computer")
        .help([mode, scope, filesystemNote].compactMap { $0 }.joined(separator: "\n"))
    }

    private func approvalOption(_ title: String, autoApprove: Bool) -> some View {
        Button { onSelect(autoApprove) } label: {
            if selection == autoApprove {
                Label(title, systemImage: "checkmark")
            } else {
                Text(title)
            }
        }
        .accessibilityAddTraits(selection == autoApprove ? [.isSelected] : [])
    }
}

private struct ChatHeaderMenuLabel: View {
    let title: String?
    let icon: String
    var active = false
    let compact: Bool

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: icon).font(.caption.weight(.semibold))
            if let title {
                Text(title).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.tail)
            }
            Image(systemName: "chevron.down").font(.caption2.weight(.semibold))
        }
        .foregroundStyle(Color.primary)
        .frame(height: 16)
        .padding(.horizontal, compact ? 8 : 12)
        .padding(.vertical, 8)
        .background(active ? Theme.bubble : Theme.card, in: Capsule())
        .overlay { Capsule().strokeBorder(Theme.hairline).allowsHitTesting(false) }
        .contentShape(Capsule())
    }
}

struct ChatButtonHover: ViewModifier {
    var tint = Color.primary.opacity(0.09)
    var shape = AnyShape(Capsule())
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var isHovered = false

    func body(content: Content) -> some View {
        let highlighted = isHovered && isEnabled
        content
            .overlay { shape.fill(tint).opacity(highlighted ? 1 : 0).allowsHitTesting(false) }
            .onHover { isHovered = $0 }
            .animation(reduceMotion ? nil : .easeOut(duration: 0.12), value: highlighted)
    }
}

struct ComposerAttachmentDraft {
    var files: [ComposerFile] = []
    var pendingDrops = 0
    var error: String?

    var hasOversizedFiles: Bool { files.contains { $0.isOversized } }

    mutating func append(_ file: ComposerFile) {
        guard !files.contains(where: { $0.url.standardizedFileURL == file.url.standardizedFileURL }) else { return }
        files.append(file)
    }

    @MainActor
    mutating func appendClipboardImages() -> Bool {
        var handled = false
        var errorMessage: String?
        for item in NSPasteboard.general.pasteboardItems ?? [] {
            do {
                guard let file = try ComposerFile.clipboardImage(from: item) else { continue }
                append(file)
                handled = true
            } catch CocoaError.fileReadTooLarge {
                errorMessage = "A clipboard image exceeds the 25 MB attachment limit."
            } catch {
                errorMessage = "Couldn’t attach an image from the clipboard."
            }
        }
        guard handled || errorMessage != nil else { return false }
        error = errorMessage
        return true
    }
}

struct ComposerFile: Identifiable, Sendable {
    let id = UUID()
    let url: URL
    let isOversized: Bool
    private let temporaryImage: TemporaryComposerImage?

    init(url: URL) {
        self.url = url
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }
        let metadata = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        isOversized = metadata?.isRegularFile == true
            && (metadata?.fileSize ?? 0) > ChatAttachments.maximumFileBytes
        temporaryImage = nil
    }

    private init(image: TemporaryComposerImage) {
        url = image.url
        isOversized = false
        temporaryImage = image
    }

    private static let standardImages: [UTType] = [.png, .jpeg, .gif, .tiff, .heic, .heif, .bmp, .ico, .svg, .webP, .image]

    static func accepts(_ item: NSItemProvider) -> Bool {
        item.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) || imageType(in: item.registeredTypeIdentifiers) != nil
    }

    private static func imageType(in identifiers: [String]) -> UTType? {
        identifiers.lazy.compactMap { identifier -> UTType? in
            guard let type = UTType(identifier), type.conforms(to: .image) else { return nil }
            return type
        }.first
    }

    static func clipboardImage(from item: NSPasteboardItem) throws -> ComposerFile? {
        if let address = item.string(forType: .fileURL), let url = URL(string: address), url.isFileURL,
           UTType(filenameExtension: url.pathExtension)?.conforms(to: .image) == true {
            return ComposerFile(url: url)
        }
        let identifiers = item.types.map(\.rawValue)
        // Clipboard copies can represent the same image as both PNG and TIFF.
        let type = standardImages.first { identifiers.contains($0.identifier) } ?? imageType(in: identifiers)
        guard let type else { return nil }
        guard let data = item.data(forType: NSPasteboard.PasteboardType(type.identifier)), !data.isEmpty else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let image = try TemporaryComposerImage(data: data, type: type)
        return ComposerFile(image: image)
    }

    static func load(from item: NSItemProvider, completion: @escaping @Sendable (ComposerFile?) -> Void) {
        if item.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
            item.loadObject(ofClass: NSURL.self) { value, _ in
                guard let url = value as? URL, url.isFileURL else {
                    completion(nil)
                    return
                }
                completion(ComposerFile(url: url))
            }
            return
        }
        guard let type = imageType(in: item.registeredTypeIdentifiers) else {
            completion(nil)
            return
        }
        item.loadFileRepresentation(forTypeIdentifier: type.identifier) { url, _ in
            if let url {
                let image = try? TemporaryComposerImage(copying: url, type: type)
                completion(image.map { ComposerFile(image: $0) })
                return
            }
            item.loadDataRepresentation(forTypeIdentifier: type.identifier) { data, _ in
                let image = data.flatMap { try? TemporaryComposerImage(data: $0, type: type) }
                completion(image.map { ComposerFile(image: $0) })
            }
        }
    }
}

/// Holds a private copy of image data for as long as it remains in the draft.
private final class TemporaryComposerImage: Sendable {
    let url: URL
    private let directory: URL

    convenience init(copying source: URL, type: UTType) throws {
        let metadata = try source.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        guard metadata.isRegularFile == true, let bytes = metadata.fileSize, bytes <= ChatAttachments.maximumFileBytes else {
            throw CocoaError(.fileReadTooLarge)
        }
        try self.init(suffix: type.preferredFilenameExtension ?? source.pathExtension) { target in
            try FileManager.default.copyItem(at: source, to: target)
        }
    }

    convenience init(data: Data, type: UTType) throws {
        guard data.count <= ChatAttachments.maximumFileBytes else { throw CocoaError(.fileReadTooLarge) }
        try self.init(suffix: type.preferredFilenameExtension ?? "") { target in
            try data.write(to: target, options: .withoutOverwriting)
        }
    }

    private init(suffix: String, write: (URL) throws -> Void) throws {
        let files = FileManager.default
        directory = files.temporaryDirectory.appendingPathComponent("agent-s-draft-\(UUID().uuidString)", isDirectory: true)
        url = directory.appendingPathComponent(suffix.isEmpty ? "Image" : "Image.\(suffix)")
        try files.createDirectory(at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        do {
            try write(url)
        } catch {
            try? files.removeItem(at: directory)
            throw error
        }
    }

    deinit { try? FileManager.default.removeItem(at: directory) }
}

struct ChatAttachmentPreview: View {
    private let name: String
    private let file: ComposerFile?
    private let preview: NSImage?
    private let remove: (() -> Void)?
    @State private var draftPreview: Data?

    init(file: ComposerFile, remove: @escaping () -> Void) {
        name = file.url.lastPathComponent
        self.file = file
        preview = nil
        self.remove = remove
    }

    init(name: String, preview: NSImage?) {
        self.name = name
        file = nil
        self.preview = preview
        remove = nil
    }

    var body: some View {
        VStack(alignment: file == nil ? .center : .leading, spacing: 4) {
            if let preview {
                Color.clear
                    .frame(height: 150)
                    .frame(idealWidth: 200, maxWidth: 200)
                    .background(Theme.bubble)
                    .overlay {
                        Image(nsImage: preview).resizable().scaledToFit()
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                    .accessibilityHidden(true)
            } else if let draftPreview, let image = NSImage(data: draftPreview) {
                let scale = min(88 / image.size.width, 64 / image.size.height)
                Image(nsImage: image)
                    .resizable()
                    .frame(width: image.size.width * scale, height: image.size.height * scale)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                    .accessibilityHidden(true)
            }
            ChatAttachmentChip(name: name, remove: remove)
                .frame(maxWidth: preview == nil ? nil : 200)
        }
        .task(id: file?.id) {
            guard let file else { return }
            let data = await Task.detached(priority: .userInitiated) {
                withExtendedLifetime(file) { ChatAttachments.imagePreview(for: file.url, maximumPixelSize: 176) }
            }.value
            if !Task.isCancelled { draftPreview = data }
        }
    }
}

struct GeneratedAttachments: View {
    let text: String
    let resolve: ((URL) -> URL?)?

    static func files(in text: String, resolve: (URL) -> URL?) -> [URL] {
        var seen = Set<URL>()
        return GroupChatTaskAsset.links(in: text).compactMap { _, link in
            guard link.isFileURL, link.path.hasPrefix("/"), let file = resolve(link),
                  seen.insert(file).inserted,
                  (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
            else { return nil }
            return file
        }
    }

    nonisolated static func download(_ file: URL, to folder: URL) throws -> URL {
        let destination = SandboxFiles.uniqueURL(in: folder, named: file.lastPathComponent)
        try FileManager.default.copyItem(at: file, to: destination)
        return destination
    }

    var body: some View {
        if let resolve {
            let files = Self.files(in: text, resolve: resolve)
            ChatMessageAttachments(names: files.map { $0.lastPathComponent }, previews: nil,
                                   attachmentURL: { files[$0] }, downloadable: true)
        }
    }
}

struct ChatMessageAttachments: View {
    let names: [String]
    let previews: [Data?]?
    var attachmentURL: ((Int) -> URL?)? = nil
    var downloadable = false

    private func download(_ url: URL) {
        Task {
            do {
                let local = try await Task.detached(priority: .userInitiated) {
                    let folder = try FileManager.default.url(for: .downloadsDirectory, in: .userDomainMask,
                                                             appropriateFor: nil, create: true)
                    return try GeneratedAttachments.download(url, to: folder)
                }.value
                NSWorkspace.shared.activateFileViewerSelecting([local])
            } catch {
                NSApp.presentError(error)
            }
        }
    }

    var body: some View {
        if !names.isEmpty {
            ChatAttachmentLayout(leading: downloadable) {
                ForEach(Array(names.enumerated()), id: \.offset) { index, name in
                    let data = previews.flatMap { $0.indices.contains(index) ? $0[index] : nil }
                    let preview = data.flatMap(NSImage.init(data:))
                    let card = ChatAttachmentPreview(name: name, preview: preview)
                    Group {
                        if let url = attachmentURL?(index) {
                            HStack(spacing: 6) {
                                Button { NSWorkspace.shared.open(url) } label: { card }
                                    .accessibilityLabel("Open \(name)")
                                if downloadable {
                                    Button { download(url) } label: {
                                        Image(systemName: "arrow.down.circle").font(.title3)
                                    }
                                    .help("Download to Downloads")
                                    .accessibilityLabel("Download \(name)")
                                }
                            }
                            .buttonStyle(.plain)
                            .contextMenu {
                                Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                            }
                        } else {
                            card
                        }
                    }
                    .layoutValue(key: ChatAttachmentLayout.HasPreview.self, value: preview != nil)
                }
            }
        }
    }
}

private struct ChatAttachmentLayout: Layout {
    let leading: Bool
    struct HasPreview: LayoutValueKey {
        static let defaultValue = false
    }

    private struct Row {
        var sizes: [CGSize] = []
        var width: CGFloat = 0
        var height: CGFloat = 0
    }

    private let columnSpacing: CGFloat = 8
    private let rowSpacing: CGFloat = 4

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let rows = rows(fitting: proposal.width ?? .infinity, subviews: subviews)
        let height = rows.reduce(CGFloat.zero) { $0 + $1.height }
        return CGSize(width: rows.map(\.width).max() ?? 0,
                      height: height + CGFloat(max(0, rows.count - 1)) * rowSpacing)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var y = bounds.minY
        var index = subviews.startIndex
        for row in rows(fitting: proposal.width ?? .infinity, subviews: subviews) {
            var x = leading ? bounds.minX : bounds.maxX - row.width
            for size in row.sizes {
                subviews[index].place(at: CGPoint(x: x, y: y), anchor: .topLeading, proposal: ProposedViewSize(size))
                index = subviews.index(after: index)
                x += size.width + columnSpacing
            }
            y += row.height + rowSpacing
        }
    }

    private func rows(fitting width: CGFloat, subviews: Subviews) -> [Row] {
        var rows: [Row] = []
        var row = Row()
        for subview in subviews {
            let ideal = subview.sizeThatFits(.unspecified)
            let size = ideal.width <= width ? ideal
                : subview.sizeThatFits(ProposedViewSize(width: width, height: nil))
            let hasPreview = subview[HasPreview.self]
            if !row.sizes.isEmpty && (!hasPreview || row.width + columnSpacing + size.width > width) {
                rows.append(row)
                row = Row()
            }
            if !row.sizes.isEmpty { row.width += columnSpacing }
            row.sizes.append(size)
            row.width += size.width
            row.height = max(row.height, size.height)
            if !hasPreview {
                rows.append(row)
                row = Row()
            }
        }
        if !row.sizes.isEmpty { rows.append(row) }
        return rows
    }
}

private struct ChatAttachmentChip: View {
    let name: String
    var remove: (() -> Void)? = nil

    var body: some View {
        let type = UTType(filenameExtension: (name as NSString).pathExtension)
        HStack(spacing: 6) {
            Image(systemName: type?.conforms(to: .image) == true ? "photo" : "doc")
                .foregroundStyle(.secondary)
                .accessibilityHidden(true)
            Text(verbatim: name)
                .lineLimit(1)
                .truncationMode(.middle)
            if let remove {
                Button(action: remove) {
                    Image(systemName: "xmark").font(.caption2.weight(.semibold))
                        .frame(width: 16, height: 16)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .accessibilityLabel("Remove \(name)")
                .help("Remove attachment")
            }
        }
        .font(.caption)
        .frame(maxWidth: 220)
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 8))
        .help(name)
    }
}

/// Listens to user scrolling in the transcript, separately from programmatic layout changes.
struct TranscriptScrollObserver: NSViewRepresentable {
    var followLatest: (() -> Bool)? = nil
    let onScroll: (NSScrollView) -> Void

    func makeNSView(context: Context) -> ObserverView { ObserverView() }
    func updateNSView(_ view: ObserverView, context: Context) {
        view.onScroll = onScroll
        view.followLatest = followLatest
    }

    final class ObserverView: NSView {
        var onScroll: ((NSScrollView) -> Void)?
        var followLatest: (() -> Bool)?
        private var followPending = false
        private struct Heights: Equatable {
            let viewport: CGFloat
            let document: CGFloat
        }
        private var lastSize: Heights?
        private var clampPending = false
        /// Whether a gesture owns the offset right now. Set at the gesture's start notification,
        /// which arrives before its first bounds change.
        private(set) var isTrackingLiveScroll = false

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            NotificationCenter.default.removeObserver(self)
            guard window != nil, let scrollView = enclosingScrollView else { return }
            let center = NotificationCenter.default
            // The start notification arrives before the first bounds change of a gesture, so the
            // guard is already set when that change asks for a correction.
            center.addObserver(self, selector: #selector(willStartScroll(_:)),
                               name: NSScrollView.willStartLiveScrollNotification, object: scrollView)
            center.addObserver(self, selector: #selector(didScroll(_:)),
                               name: NSScrollView.didLiveScrollNotification, object: scrollView)
            center.addObserver(self, selector: #selector(didEndScroll(_:)),
                               name: NSScrollView.didEndLiveScrollNotification, object: scrollView)
            // A lazy stack reports estimated row heights, so the bottom anchor can resolve past the
            // real end of the document and leave the viewport drawing nothing. Clamp it back after
            // anything that changes the layout, but never while the user is still scrolling.
            if let document = scrollView.documentView {
                document.postsFrameChangedNotifications = true
                center.addObserver(self, selector: #selector(layoutChanged(_:)),
                                   name: NSView.frameDidChangeNotification, object: document)
            }
            scrollView.contentView.postsBoundsChangedNotifications = true
            center.addObserver(self, selector: #selector(layoutChanged(_:)),
                               name: NSView.boundsDidChangeNotification, object: scrollView.contentView)
            if let window {
                center.addObserver(self, selector: #selector(layoutChanged(_:)),
                                   name: NSWindow.didResizeNotification, object: window)
            }
            lastSize = nil
            scheduleFollow(scrollView)
            Self.clamp(scrollView)
        }

        override func viewDidMoveToSuperview() {
            super.viewDidMoveToSuperview()
            if superview == nil { NotificationCenter.default.removeObserver(self) }
        }

        @objc func willStartScroll(_ notification: Notification) {
            isTrackingLiveScroll = true
        }

        @objc private func didScroll(_ notification: Notification) {
            guard let scrollView = notification.object as? NSScrollView else { return }
            isTrackingLiveScroll = true
            onScroll?(scrollView)
        }

        @objc func didEndScroll(_ notification: Notification) {
            isTrackingLiveScroll = false
            if let scrollView = notification.object as? NSScrollView { Self.clamp(scrollView) }
        }

        // Ignore offset-only notifications, including our own correction. Sample the latest
        // dimensions once per burst so streaming cannot enqueue a scroll per layout pass.
        private func scheduleFollow(_ scrollView: NSScrollView) {
            guard followLatest != nil, !followPending, let document = scrollView.documentView else { return }
            let size = Heights(viewport: scrollView.contentView.bounds.height, document: document.bounds.height)
            guard size != lastSize else { return }
            lastSize = size
            guard followLatest?() == true else { return }
            followPending = true
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(32)) { [weak self] in
                guard let self else { return }
                self.followPending = false
                guard !self.isTrackingLiveScroll, self.followLatest?() == true,
                      let scroll = self.enclosingScrollView, let document = scroll.documentView else { return }
                let clip = scroll.contentView
                self.lastSize = Heights(viewport: clip.bounds.height, document: document.bounds.height)
                guard let y = Self.followOriginY(clip.bounds.origin.y, documentHeight: document.bounds.height,
                                                 viewportHeight: clip.bounds.height) else { return }
                clip.scroll(to: NSPoint(x: clip.bounds.origin.x, y: y))
                scroll.reflectScrolledClipView(clip)
            }
        }

        nonisolated static func followOriginY(_ origin: CGFloat, documentHeight: CGFloat,
                                              viewportHeight: CGFloat) -> CGFloat? {
            let bottom = documentHeight - viewportHeight
            guard viewportHeight > 0, bottom > 0, bottom - origin > 0.5 else { return nil }
            return bottom
        }

        @objc private func layoutChanged(_ notification: Notification) {
            // A gesture owns the offset, including the rubber band past the end.
            guard !isTrackingLiveScroll else { return }
            if let scroll = enclosingScrollView { scheduleFollow(scroll) }
            // A bounds change can arrive in the middle of SwiftUI applying layout, followed by the
            // real one. Correct after the pass has settled, and only if the user hasn't taken over.
            guard !clampPending else { return }
            clampPending = true
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.clampPending = false
                guard !self.isTrackingLiveScroll, let scrollView = self.enclosingScrollView else { return }
                Self.clamp(scrollView)
            }
        }

        /// The offset to write, or nil when the clip view is already inside the document. Only an
        /// offset past the end is corrected; a reading position further up is left where it is.
        nonisolated static func clampedOriginY(_ originY: CGFloat, documentHeight: CGFloat,
                                               viewportHeight: CGFloat) -> CGFloat? {
            let limit = max(0, documentHeight - viewportHeight)
            return originY > limit ? limit : nil
        }

        /// Keep the clip view inside the document. Only an offset past the end is corrected; a
        /// reading position further up is left exactly where the user put it.
        static func clamp(_ scrollView: NSScrollView) {
            guard let document = scrollView.documentView else { return }
            let clip = scrollView.contentView
            guard let y = clampedOriginY(clip.bounds.origin.y, documentHeight: document.bounds.height,
                                         viewportHeight: clip.bounds.height) else { return }
            clip.setBoundsOrigin(NSPoint(x: clip.bounds.origin.x, y: y))
        }

        override func hitTest(_ point: NSPoint) -> NSView? { nil }
    }
}

struct ChatRow: View {
    let item: ChatItem
    var onHandoffDecision: ((UUID, Bool) -> Void)?
    var neutralUserMessages = false
    var isEmailDraftEditable = false

    var preparesMarkdownInBackground = false
    var generatedURL: ((URL) -> URL?)? = nil

    var body: some View {
        switch item.kind {
        case .user:
            if let sender = item.handoffSender {
                incomingHandoff(from: sender)
            } else {
                HStack {
                    Spacer(minLength: 120)
                    VStack(alignment: .trailing, spacing: 4) {
                        if item.isSteering == true {
                            Text("Steering").font(.caption).foregroundStyle(.secondary)
                        }
                        handoffAttribution
                        let attachments = item.attachmentNames ?? []
                        if !item.text.isEmpty || attachments.isEmpty {
                            UserPromptBubble(prompt: item.text, neutral: neutralUserMessages)
                        }
                        ChatMessageAttachments(names: attachments, previews: item.attachmentPreviews)
                    }
                }
            }
        case .agent:
            VStack(alignment: .leading, spacing: 4) {
                handoffAttribution
                ChatReplyContent(text: item.text, messageID: item.id, isEmailDraftEditable: isEmailDraftEditable,
                                 preparesMarkdownInBackground: preparesMarkdownInBackground)
                    .equatable()
                    .multilineTextAlignment(.leading)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, 4)
                GeneratedAttachments(text: item.text, resolve: generatedURL)
            }
        case .step:
            ChatActivityBar(steps: ArraySlice([item]), isCurrentTurnRunning: false, showsWorking: false)
        case let .approval(id, linkOnly, url, answer):
            ApprovalCard(id: id, text: item.text, linkOnly: linkOnly, url: url, answer: answer,
                         isTaskApproval: item.isTaskApproval == true,
                         requiresIndividualApproval: item.requiresIndividualApproval == true,
                         isFilesystemApproval: item.isFilesystemApproval == true)
        case let .notice(isError):
            if let share = item.handoffShare {
                HandoffShareCard(share: share, text: item.text, onDecision: onHandoffDecision)
            } else {
                VStack(alignment: .leading, spacing: 4) {
                    handoffAttribution
                    Text(item.text).font(.callout).foregroundStyle(isError ? Color.red : Color.secondary)
                    if item.needsOpenRouterKey == true { OpenRouterKeyRecovery() }
                }
                .padding(.horizontal, 4)
            }
        }
    }

    private func incomingHandoff(from sender: HandoffSender) -> some View {
        HStack(alignment: .top, spacing: 8) {
            AgentAvatar(name: sender.name, avatarImage: sender.avatarImage, avatarColor: sender.avatarColor,
                        harness: sender.harness, size: 24)
                .accessibilityHidden(true)
            UserPromptBubble(prompt: item.text, senderName: sender.name)
                .multilineTextAlignment(.leading)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder private var handoffAttribution: some View {
        if let label = item.handoffLabel {
            Text(verbatim: label).font(.caption).foregroundStyle(.secondary)
        }
    }
}

private struct HandoffShareCard: View {
    let share: HandoffShare
    let text: String
    let onDecision: ((UUID, Bool) -> Void)?

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 8) {
                let participant = share.replyFrom ?? share.destination
                AgentAvatar(name: participant.name, avatarImage: participant.avatarImage,
                            avatarColor: participant.avatarColor, harness: participant.harness, size: 24)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: title).font(.callout.weight(.semibold))
                        .foregroundStyle(isAwaiting ? Color.primary : Color.secondary)
                    Text(verbatim: subtitle).font(.caption).foregroundStyle(.secondary)
                }
                .fixedSize(horizontal: false, vertical: true)
                if share.state == .drafting {
                    Spacer(minLength: 0)
                    ProgressView().controlSize(.small).accessibilityHidden(true)
                    if let onDecision {
                        Button("Cancel", role: .cancel) { onDecision(share.id, false) }
                            .buttonStyle(.bordered).controlSize(.small)
                    }
                }
            }
            if isAwaiting {
                messagePreview
                if let onDecision {
                    HStack(spacing: 8) {
                        Spacer(minLength: 0)
                        Button(isReply ? "Dismiss" : "Cancel", role: .cancel) { onDecision(share.id, false) }
                            .buttonStyle(.bordered)
                        Button(isReply ? "Continue with reply" : "Approve and share") { onDecision(share.id, true) }
                            .buttonStyle(.borderedProminent).tint(Theme.accent)
                    }
                    .controlSize(.small)
                }
            } else if share.state != .drafting && !text.isEmpty {
                DisclosureGroup(isReply ? "View reply" : "View message") {
                    messagePreview.padding(.top, 4)
                }
                .font(.caption)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(isAwaiting ? Theme.card : Theme.bubble, in: RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Theme.hairline).allowsHitTesting(false))
    }

    private var isAwaiting: Bool { share.state == .awaitingApproval }
    private var isReply: Bool { share.replyFrom != nil }

    private var title: String {
        if let sender = share.replyFrom {
            return share.state == .sending ? "Continuing with \(sender.name)’s reply" : "Reply from \(sender.name)"
        }
        let name = share.destination.name
        switch share.state {
        case .drafting: return "Preparing message for \(name)…"
        case .awaitingApproval: return "Share with \(name)?"
        case .queued: return "Queued to share with \(name)"
        case .sending: return "Sending to \(name)"
        case .shared: return "Shared with \(name)"
        case .canceled: return "Sharing with \(name) canceled"
        case .failed: return "Couldn’t confirm sharing with \(name)"
        case .expired: return "Approval to share with \(name) expired"
        }
    }

    private var subtitle: String {
        guard isReply else { return share.route }
        switch share.state {
        case .drafting, .sending: return share.route
        case .awaitingApproval: return "Continue using \(share.route)"
        case .queued: return "Continuation queued"
        case .shared: return "Continued with reply"
        case .canceled: return "Dismissed"
        case .failed: return "Couldn’t continue"
        case .expired: return "Continuation expired"
        }
    }

    private var messagePreview: some View {
        let details = Text(verbatim: text)
            .font(.callout)
            .textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)

        return ViewThatFits(in: .vertical) {
            details
            ScrollView { details }
        }
        .frame(maxHeight: 180, alignment: .topLeading)
        .fixedSize(horizontal: false, vertical: true)
        .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 10))
    }
}

/// A pending action or task start, or a link that needs the user’s attention.
struct ApprovalCard: View {
    @EnvironmentObject private var agent: AgentSession
    let id: String
    let text: String
    let linkOnly: Bool
    let url: URL?
    let answer: String?
    var isTaskApproval = false
    var requiresIndividualApproval = false
    var isFilesystemApproval = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if isFilesystemApproval {
                Label("Codex requests filesystem access", systemImage: "folder.badge.questionmark").font(.callout.bold())
                if answer == nil {
                    Text("Codex needs your approval to expand its sandbox access.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Text(verbatim: text).font(.callout).textSelection(.enabled)
            } else {
                Label(text, systemImage: "hand.raised").font(.callout)
            }
            if let answer, isFilesystemApproval {
                let status = answer == "approve_for_session" ? "Allowed for this session" : answer == "approve" ? "Allowed once" : "Denied"
                Text(status).font(.caption).foregroundStyle(.secondary)
            } else if let answer {
                let status = answer == "deny" ? (isTaskApproval ? "Canceled" : "Denied") : "Approved"
                Text(status).font(.caption).foregroundStyle(.secondary)
            } else if linkOnly {
                if let url { Link("Open to continue", destination: url) }
                Text("Sai continues once it's done.").font(.caption).foregroundStyle(.secondary)
            } else if isFilesystemApproval {
                ViewThatFits(in: .horizontal) {
                    HStack { filesystemActions }
                    VStack(alignment: .leading) { filesystemActions }
                }
            } else {
                HStack {
                    Button(isTaskApproval ? "Start task" : "Approve") { agent.answer(approval: id, with: "approve") }
                        .buttonStyle(.borderedProminent).tint(Theme.accent)
                    if !isTaskApproval && !requiresIndividualApproval {
                        Button("Approve for this task") { agent.answer(approval: id, with: "approve_for_task") }
                    }
                    Button(isTaskApproval ? "Cancel" : "Deny") { agent.answer(approval: id, with: "deny") }
                }
            }
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 16).stroke(Theme.hairline))
    }

    @ViewBuilder private var filesystemActions: some View {
        Button("Allow once") { agent.answer(approval: id, with: "approve") }
            .buttonStyle(.borderedProminent).tint(Theme.accent)
        if agent.supportsCodexSessionGrants {
            Button("Allow for this session") { agent.answer(approval: id, with: "approve_for_session") }
        }
        Button("Deny") { agent.answer(approval: id, with: "deny") }
    }
}

/// Compares the memory needed to turn on the computer with what the Mac has free.
private struct MemoryBanner: View {
    @EnvironmentObject private var model: AppModel
    @State private var free: UInt64?

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: short ? "exclamationmark.triangle.fill" : "power")
                .foregroundStyle(short ? Color.orange : Color.secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(short ? "Your Mac may not have enough memory free." : "The computer is off.")
                    .font(.callout).foregroundStyle(short ? Color.primary : Color.secondary)
                Text(detail).font(.caption).foregroundStyle(.secondary).lineLimit(2)
            }
            Spacer()
            Button("Turn on") { Task { await model.start() } }
                .buttonStyle(.borderedProminent).tint(Theme.accent)
        }
        .padding(.horizontal, 14).padding(.vertical, 10)
        .background(RoundedRectangle(cornerRadius: 14).fill(Theme.bubble))
        .task { await watch() }
    }

    private var short: Bool { free.map { $0 < model.computerMemory.bytes } ?? false }

    private var detail: String {
        let allocation = "The computer is configured for \(SystemMemory.format(model.computerMemory.bytes))."
        guard let free else { return allocation }
        let summary = allocation + " \(SystemMemory.format(free)) of \(SystemMemory.format(SystemMemory.total)) is free."
        return summary + (short ? " Quit some apps first, or it may be slow." : "")
    }

    /// Rechecks every few seconds while the banner shows (apps open and close).
    private func watch() async {
        while !Task.isCancelled {
            free = SystemMemory.available()
            try? await Task.sleep(for: .seconds(5))
        }
    }
}

/// What a This Mac agent needs from macOS and this Mac, each with a way to fix it.
struct MacAccessList: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            MacAccessRows(showsHarnessSetup: true)
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 14).fill(Theme.bubble))
        .onAppear { model.refreshMacAccess() }
    }
}

/// Shared permission controls that also fit inside Settings' grouped form.
struct MacAccessRows: View {
    @EnvironmentObject private var model: AppModel
    var showsHarnessSetup = false

    var body: some View {
        Group {
            row("Accessibility", detail: "To click and type in your apps", ok: model.macAccessibility) {
                Button("Allow…") {
                    model.refreshMacAccess()
                    if !model.macAccessibility { MacAccess.askForAccessibility() }
                }
            }
            row("Screen Recording", detail: "For screenshots (optional)", ok: model.macScreenRecording) {
                Button("Allow…") {
                    model.refreshMacAccess()
                    if !model.macScreenRecording { MacAccess.askForScreenRecording() }
                }
            }
            if showsHarnessSetup {
                row("Mac automation", detail: "Included with Agent S", ok: MacAccess.hasAutomationRuntime) { EmptyView() }
                if model.harness == .claudeCode {
                    row("Claude Code", detail: "claude.com/claude-code", ok: BoxAccount.claude != nil) { EmptyView() }
                }
            }
            if !model.macAccessibility || !model.macScreenRecording {
                Text("All This Mac agents share these permissions. After updating them in System Settings, return to Agent S. Screen Recording may require reopening the app.")
                    .font(.caption).foregroundStyle(.secondary)
                Button("Check permissions") { model.refreshMacAccess() }
                    .controlSize(.small)
            }
        }
    }

    private func row<Action: View>(_ title: String, detail: String, ok: Bool, @ViewBuilder action: () -> Action) -> some View {
        HStack(spacing: 10) {
            Image(systemName: ok ? "checkmark.circle.fill" : "circle")
                .foregroundStyle(ok ? Color.green : Color.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(.callout)
                Text(detail).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if !ok { action() }
        }
    }
}

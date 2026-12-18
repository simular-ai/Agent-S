import AppKit
import SwiftUI
import AgentSCore

/// One agent's settings: its name, where it runs, its harness and model, and which computer it
/// uses. Opened by right-clicking the agent in the sidebar; it edits the selected agent.
struct AgentSettings: View {
    @EnvironmentObject private var model: AppModel
    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var showsOllamaCatalog = false

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                AgentAvatar(config: model.agent.config, size: 40)
                VStack(alignment: .leading, spacing: 2) {
                    Text(model.agent.config.name).font(.headline)
                    Text(model.privacy.location.displayName).font(.callout).foregroundStyle(.secondary)
                }
                Spacer()
            }
            .padding(16)
            Divider()
            Form {
                Section("Agent") {
                    TextField("Name", text: $name)
                        .onSubmit(saveName)
                    LabeledContent("Works on", value: model.agent.config.usesLocalComputer
                                   ? "A Linux VM on this Mac"
                                   : model.privacy == .thisMac ? "This Mac itself"
                                   : "The cloud: \(model.computer?.displayName ?? "a cloud computer")")
                }

                Section("Model") {
                    Picker("Harness", selection: $model.harness) {
                        ForEach(Harness.allowed(in: model.privacy, computer: model.computer)) { Text($0.displayName).tag($0) }
                    }
                    if !model.agent.config.usesLocalComputer, model.harness == .deepSeek, !DeepSeekTurn.isAvailable {
                        DeepSeekInstallHelp()
                    }
                    if model.harness != .sai, model.availableProviders.count > 1 {
                        Picker("Provider", selection: $model.provider) {
                            ForEach(model.availableProviders) { Text($0.displayName).tag($0) }
                        }
                    } else if model.harness != .sai {
                        LabeledContent("Provider", value: model.provider.displayName)
                    }
                    if model.usesOllama {
                        if model.privacy.location != .cloud {
                            Label("Choose a local Ollama model for private inference on this Mac.", systemImage: "lock")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        Picker("Model", selection: $model.agentModel) {
                            ForEach(model.modelChoices, id: \.self) { Text(model.ollamaOptionTitle($0)).tag($0) }
                        }
                        Button("Browse Ollama models…") { showsOllamaCatalog = true }
                        OllamaModelSetup(name: model.agentModel)
                    }
                    if model.harness != .sai, model.provider.usesAccount {
                        AccountModelPicker(route: AppModel.AccountRoute(model.agent.config), selection: $model.accountModel,
                                           thinkingLevel: $model.accountThinkingLevel)
                            .disabled(model.agent.isRunning)
                        if let billing = model.provider.accountBillingLabel {
                            LabeledContent("Billing", value: billing)
                        }
                        HarnessAccountSetup { dismiss() }
                    }
                }

                if model.privacy == .thisMac, model.harness == .codex {
                    CodexAccessSettings(agent: model.agent).id(model.agent.id)
                    if model.agent.config.localCodexSandboxMode == .sandbox {
                        CodexFilesystemAccessSettings(agentID: model.agent.id)
                    }
                }

                if model.computer == .box { BoxSettings() }
                if model.harness == .sai {
                    SaiSettings()
                } else if model.provider == .openRouter {
                    OpenRouterSettings()
                } else if model.provider.usesOpenAICompatibleProxy {
                    OpenAICompatibleSettings().id("\(model.selectedAgentID)-\(model.provider.rawValue)")
                }
            }
            .formStyle(.grouped)
            Divider()
            HStack {
                Button("New conversation") { model.agent.reset() }
                Spacer()
                Button("Done") { saveName(); dismiss() }.keyboardShortcut(.defaultAction)
            }
            .padding(12)
        }
        .frame(width: 520, height: 560)
        .sheet(isPresented: $showsOllamaCatalog) {
            OllamaCatalogView(selection: $model.agentModel)
        }
        .onAppear { name = model.agent.config.name }
        .task(id: model.usesOllama ? model.selectedAgentID : nil) {
            if model.usesOllama { await model.refreshOllama() }
        }
    }

    private func saveName() {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty, trimmed != model.agent.config.name { model.rename(model.agent, to: trimmed) }
    }
}

private struct CodexAccessSettings: View {
    @EnvironmentObject private var model: AppModel
    @ObservedObject var agent: AgentSession
    @State private var isChoosingFolder = false
    @State private var error: String?

    var body: some View {
        let folder = agent.config.codexWorkspaceURL
        let mode = agent.config.localCodexSandboxMode ?? .sandbox
        let canChange = model.canChangeCodexAccess(for: agent)
        Section("Codex Access") {
            CodexSandboxPicker(selection: Binding(
                get: { mode },
                set: { choice in
                    do {
                        try model.setCodexSandboxMode(choice, for: agent)
                        error = nil
                    } catch {
                        self.error = error.localizedDescription
                    }
                }
            ))
            .disabled(isChoosingFolder || !canChange)
        }
        Section("Workspace") {
            LabeledContent("Folder") {
                Text(folder?.path ?? "No folder selected")
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.trailing)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
            HStack {
                Button(folder == nil ? "Choose folder…" : "Change folder…") {
                    Task { await chooseFolder() }
                }
                if folder != nil {
                    Button("Clear folder") { saveFolder(nil) }
                }
            }
            .disabled(isChoosingFolder || !canChange)
            Text(mode == .sandbox
                 ? "A workspace is optional. Codex can ask for access to specific paths in chat."
                 : "The workspace sets the folder where Codex starts.")
                .font(.caption).foregroundStyle(.secondary)
            if !canChange {
                Text("You can change Codex access and the folder after this agent finishes working.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let error {
                Text(verbatim: error).font(.caption).foregroundStyle(.red)
            }
        }
    }

    private func chooseFolder() async {
        guard !isChoosingFolder else { return }
        isChoosingFolder = true
        error = nil
        defer { isChoosingFolder = false }

        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = false
        panel.directoryURL = agent.config.codexWorkspaceURL
        panel.message = "Choose a workspace folder for \(agent.config.name)."
        panel.prompt = "Choose"
        guard await panel.begin() == .OK, let folder = panel.url else { return }
        saveFolder(folder)
    }

    private func saveFolder(_ folder: URL?) {
        do {
            try model.setCodexWorkspace(folder, for: agent)
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }
}

struct CodexSandboxPicker: View {
    @Binding var selection: CodexSandboxMode

    var body: some View {
        Picker("Command access", selection: $selection) {
            ForEach(CodexSandboxMode.allCases, id: \.self) { mode in
                Text(mode.title).tag(mode)
            }
        }
        Text(selection.summary).font(.caption).foregroundStyle(.secondary)
    }
}

private struct CodexFilesystemAccessSettings: View {
    @ObservedObject private var access = CodexFilesystemAccess.shared
    let agentID: UUID

    var body: some View {
        let grants = access.grants.filter { $0.ownerID == agentID }
        Section("Filesystem Access") {
            if grants.isEmpty {
                Text("No active chat grants").foregroundStyle(.secondary)
            }
            ForEach(grants) { grant in
                VStack(alignment: .leading, spacing: 4) {
                    Text(verbatim: grant.path.path).textSelection(.enabled)
                    Text("\(grant.path.access.label) · \(grant.scope.expiryLabel)")
                        .font(.caption).foregroundStyle(.secondary)
                    if let label = grant.sessionLabel {
                        Text(verbatim: label).font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
        }
    }
}

extension ModelProvider {
    var accountBillingLabel: String? {
        switch self {
        case .claudeAccount: "Uses your Claude plan"
        case .codexAccount: "Uses your ChatGPT plan"
        case .ollama, .openRouter, .openAICompatible, .cerebras: nil
        }
    }
}

struct DeepSeekInstallHelp: View {
    var body: some View {
        Text("Install DeepSeek Harness on this Mac using Node.js 24.9 or later.")
            .font(.caption).foregroundStyle(.secondary)
        Text("npm install -g @deepseek-ai/dsh@\(DeepSeekCommand.version)")
            .font(.system(.caption, design: .monospaced)).textSelection(.enabled)
    }
}

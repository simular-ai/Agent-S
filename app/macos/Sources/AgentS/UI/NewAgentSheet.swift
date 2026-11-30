import SwiftUI
import AgentSCore

/// Agent configuration for first launch, cloud onboarding, and the + button.
struct NewAgentSheet: View {
    enum CloudSetup {
        case sai
        case box(harness: Harness, provider: ModelProvider?)
    }

    enum Mode {
        case firstAgent
        case cloudOnboarding(CloudSetup, back: () -> Void, finished: () -> Void)
        case newAgent(AgentLocation)
        /// Continue an existing local chat on a cloud computer. The brief below becomes the new
        /// cloud agent's first message; the local chat stays where it is.
        case handoff(prompt: String, computer: CloudComputer, suggestedName: String)
    }

    @EnvironmentObject private var model: AppModel
    @Environment(\.dismiss) private var dismiss
    private let mode: Mode
    private var isFirstAgent: Bool {
        if case .firstAgent = mode { return true }
        return false
    }
    private var isCloudOnboarding: Bool {
        if case .cloudOnboarding = mode { return true }
        return false
    }
    private var isHandoff: Bool {
        if case .handoff = mode { return true }
        return false
    }
    private var isBoxOnboarding: Bool { isCloudOnboarding && computer == .box }
    @State private var name: String
    @State private var handoffText: String = ""
    @State private var setupError: String?
    @State private var location: AgentLocation
    @State private var harness: Harness
    @State private var providerOverride: ModelProvider?
    @State private var selectedOllamaModel: String?
    @State private var sandboxMemory: LinuxVM.MemoryAllocation?
    @State private var showsOllamaCatalog = false
    @State private var openRouterModel = OpenRouter.suggested[0]
    @State private var openRouterZDR: Bool?
    @State private var customModel = OpenAICompatibleDraft()
    @State private var saiMachine = ""
    @State private var saiModel = "auto"
    @State private var computer: CloudComputer
    @State private var boxName = ""
    @State private var saiEndpoint = EndpointDraft(computer: .sai)
    @State private var boxEndpoint = EndpointDraft(computer: .box)
    @State private var customSaiMachine = ""
    @State private var customSaiModel = "auto"
    @State private var customSaiMachines: [SaiAPI.Machine] = []
    @State private var customSaiModels: [SaiAPI.Model] = []
    @State private var customSaiStatus: String?
    @State private var saiDiscovery: Task<Void, Never>?

    init(_ mode: Mode) {
        self.mode = mode
        switch mode {
        case .firstAgent:
            _location = State(initialValue: .linuxVM)
            _computer = State(initialValue: .sai)
            _harness = State(initialValue: .deepSeek)
            _name = State(initialValue: "Agent")
        case let .cloudOnboarding(choice, _, _):
            _location = State(initialValue: .cloud)
            switch choice {
            case .sai:
                _computer = State(initialValue: .sai)
                _harness = State(initialValue: .sai)
                _name = State(initialValue: "Sai")
            case let .box(harness, provider):
                _computer = State(initialValue: .box)
                _harness = State(initialValue: harness)
                _providerOverride = State(initialValue: provider)
                _name = State(initialValue: "Box Agent")
            }
        case let .newAgent(location):
            _location = State(initialValue: location)
            _computer = State(initialValue: .sai)
            _harness = State(initialValue: location == .cloud ? .sai : .claudeCode)
            _name = State(initialValue: "Sai")
        case let .handoff(prompt, computer, suggestedName):
            _location = State(initialValue: .cloud)
            _computer = State(initialValue: computer)
            _harness = State(initialValue: computer == .sai ? .sai : .claudeCode)
            _name = State(initialValue: suggestedName)
            _handoffText = State(initialValue: prompt)
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            if isFirstAgent || isCloudOnboarding || isHandoff {
                VStack(spacing: 8) {
                    SaiAvatar(size: 40)
                    Text(setupTitle)
                        .font(.title2.weight(.semibold))
                        .accessibilityAddTraits(.isHeader)
                    Text(setupSubtitle)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }
                .padding(.horizontal, 20)
                .padding(.top, 20)
                .padding(.bottom, 4)
            }
            Form {
                Section {
                    if isFirstAgent {
                        Label(location.displayName, systemImage: location.symbol)
                        Text("Your agent gets a separate desktop that runs on this Mac.")
                            .font(.caption).foregroundStyle(.secondary)
                        Picker("Sandbox memory", selection: Binding(
                            get: { sandboxMemory ?? model.computerMemory },
                            set: { sandboxMemory = $0 }
                        )) {
                            ForEach(LinuxVM.MemoryAllocation.allCases, id: \.self) { allocation in
                                Text(SystemMemory.format(allocation.bytes)).tag(allocation)
                            }
                        }
                    } else {
                        TextField("Name", text: $name)
                        if !isCloudOnboarding && !isHandoff {
                            Picker("Runs", selection: $location) {
                                ForEach(AgentLocation.allCases) { location in
                                    Label(location.displayName, systemImage: location.symbol).tag(location)
                                }
                            }
                            .pickerStyle(.segmented)
                            Text(location.summary).font(.caption).foregroundStyle(.secondary)
                            if location == .thisMac {
                                Label("Review each action before approving it.", systemImage: "exclamationmark.shield")
                                    .font(.caption).foregroundStyle(.orange)
                            }
                        }
                    }
                }
                if isHandoff {
                    Section("Handoff brief") {
                        TextEditor(text: $handoffText)
                            .font(.callout)
                            .frame(minHeight: 120)
                        Text("This is the first message the cloud agent receives. Your local chat stays here; files and the live screen are not moved.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                if location == .cloud, !isCloudOnboarding || isBoxOnboarding {
                    Section("Computer") {
                        if !isBoxOnboarding {
                            Picker("Computer", selection: $computer) {
                                ForEach(CloudComputer.allCases) { Text($0.displayName).tag($0) }
                            }
                            .pickerStyle(.segmented)
                            if activeEndpoint?.usesProduction == true {
                                CloudTrialCreditsNote()
                            }
                            Text(computer == .sai
                                 ? "Connect your Sai account to use its agent, model, and computer."
                                 : "Choose the harness and model provider. The harness runs on your Mac and uses only your Box’s tools.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        if computer == .box {
                            if isBoxOnboarding && boxEndpoint.usesProduction {
                                CloudTrialCreditsNote("Free trial credits for Simular Box")
                            }
                            endpointFields($boxEndpoint)
                            if isBoxOnboarding && boxEndpoint.usesProduction {
                                Link("Open Box dashboard", destination: Box.portal)
                                Text("Sign in to choose a Box. Leave the name blank to use your default Box.")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            TextField("Box name", text: $boxName, prompt: Text("Default Simular Box"))
                            if boxEndpoint.usesProduction {
                                if isBoxOnboarding, model.hasBoxKey {
                                    Label("Box key saved", systemImage: "checkmark.circle.fill")
                                        .foregroundStyle(.green)
                                } else {
                                    KeySetup.box(model)
                                }
                            }
                        }
                    }
                }
                if cloudComputer != .sai {
                    Section("Harness") {
                        Picker("Harness", selection: Binding(get: { harness }, set: selectHarness)) {
                            ForEach(availableHarnesses) { Text($0.displayName).tag($0) }
                        }
                        if isBoxOnboarding {
                            Text("The harness runs on this Mac and controls your Box remotely.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        if location != .linuxVM, harness == .deepSeek, !DeepSeekTurn.isAvailable {
                            DeepSeekInstallHelp()
                        } else if (isBoxOnboarding || isHandoff), computer == .box,
                                  harness == .claudeCode, BoxAccount.claude == nil {
                            Link("Install Claude Code on this Mac", destination: URL(string: "https://code.claude.com/docs/en/setup")!)
                        } else if (isBoxOnboarding || isHandoff), computer == .box,
                                  harness == .codex, CodexAccount.executable == nil {
                            Link("Install Codex on this Mac", destination: URL(string: "https://learn.chatgpt.com/docs/cli")!)
                        }
                    }
                }
                if harness == .sai {
                    saiSection
                } else {
                    Section("Model") {
                        if availableProviders.count > 1 {
                            Picker("Provider", selection: Binding(
                                get: { selectedProvider }, set: { providerOverride = $0 }
                            )) {
                                ForEach(availableProviders) { Text($0.displayName).tag($0) }
                            }
                        } else if let onlyProvider = availableProviders.first {
                            LabeledContent("Provider", value: onlyProvider.displayName)
                        }
                        if selectedProvider == .ollama {
                            Text("Ollama runs the model on this Mac.")
                                .font(.caption).foregroundStyle(.secondary)
                            Picker("Model", selection: Binding(
                                get: { ollamaModel }, set: { selectedOllamaModel = $0 }
                            )) {
                                ForEach(ollamaChoices, id: \.self) { name in
                                    Text(model.ollamaOptionTitle(name)).tag(name)
                                }
                            }
                            if isFirstAgent {
                                HStack(alignment: .top) {
                                    OllamaModelDetails(name: ollamaModel, sandboxMemory: localSandboxMemoryBytes)
                                    Spacer()
                                    Button("Browse models…") { showsOllamaCatalog = true }
                                }
                            } else {
                                Button("Browse Ollama models…") { showsOllamaCatalog = true }
                                OllamaModelSetup(name: ollamaModel, sandboxMemory: localSandboxMemoryBytes)
                                if model.ollamaReady {
                                    Button("Refresh model list") { Task { await model.refreshOllama() } }
                                }
                            }
                        } else if selectedProvider == .openRouter {
                            Text("OpenRouter and the selected model provider receive your messages and content the agent reads.")
                                .font(.caption).foregroundStyle(.secondary)
                            OpenRouterZDRSetting(isOn: Binding(
                                get: { openRouterZDR ?? model.openRouterRequiresZDR }, set: { openRouterZDR = $0 }
                            ), appliesOnCreate: true)
                            OpenRouterModelSearch(selection: $openRouterModel, showsSelectedInput: false)
                            if !isFirstAgent { KeySetup.openRouter(model) }
                        } else if selectedProvider == .openAICompatible {
                            OpenAICompatibleFields(draft: $customModel, harness: harness)
                            DisclosureGroup("Advanced") { OpenAICompatibleTokenFields(draft: $customModel) }
                        } else if let notice = selectedProvider.accountDataNotice {
                            LabeledContent("Model", value: "Automatic")
                            if let billing = selectedProvider.accountBillingLabel {
                                LabeledContent("Billing", value: billing)
                            }
                            Text("Sign in after creating the agent. \(notice)")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                if !isFirstAgent, !isCloudOnboarding {
                    Section {
                        Text(isHandoff
                             ? "The new cloud agent starts with the brief above. Your local chat stays here."
                             : "A new agent starts with its own chat and harness session.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            .formStyle(.grouped)
            if let setupError {
                Text(setupError)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding([.horizontal, .bottom], 12)
            }
            Divider()
            HStack {
                if case let .cloudOnboarding(_, back, _) = mode {
                    Button("Back", action: back).keyboardShortcut(.cancelAction)
                    Spacer()
                } else {
                    if isFirstAgent {
                        Text("Next, set up the sandbox and connect your model.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if !isFirstAgent {
                        Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                    }
                }
                Button(createTitle) { create() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(!canCreate)
            }
            .padding(12)
        }
        .frame(width: 520)
        .frame(minHeight: isFirstAgent || isCloudOnboarding ? nil : 600, idealHeight: 600,
               maxHeight: isFirstAgent || isCloudOnboarding ? 620 : 600)
        .sheet(isPresented: $showsOllamaCatalog) {
            OllamaCatalogView(selection: Binding(get: { ollamaModel }, set: { selectedOllamaModel = $0 }))
        }
        .onChange(of: computer) { _, _ in fitHarness() }
        .onChange(of: location) { _, _ in fitHarness() }
        .onChange(of: model.saiMachines) { _, machines in
            if saiMachine.isEmpty { saiMachine = machines.first(where: \.online)?.id ?? machines.first?.id ?? "" }
        }
        .task(id: harness != .sai && selectedProvider == .ollama) {
            if harness != .sai, selectedProvider == .ollama { await model.refreshOllama() }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            if harness != .sai, selectedProvider == .ollama, !model.ollamaReady {
                Task { await model.refreshOllama() }
            }
        }
        // Sai's computers are looked up (which reads the Sai key) only once a Sai agent is chosen.
        .task(id: harness == .sai && saiEndpoint.usesProduction && model.hasSaiKey) {
            guard harness == .sai, saiEndpoint.usesProduction, model.hasSaiKey else { return }
            await model.refreshSai(production: true)
            if saiMachine.isEmpty {
                saiMachine = model.saiMachines.first(where: \.online)?.id ?? model.saiMachines.first?.id ?? ""
            }
        }
        .onDisappear { resetCustomSaiDiscovery() }
    }

    private var setupTitle: String {
        if isFirstAgent { return "Set up your first agent" }
        if isHandoff { return computer == .sai ? "Continue in Sai" : "Continue in Box" }
        return isBoxOnboarding ? "Set up Simular Box" : "Set up Sai"
    }

    private var setupSubtitle: String {
        if isFirstAgent { return "The open-source agent that uses apps and websites on its own private desktop." }
        if isHandoff {
            return "A new cloud agent starts with the brief below. Review it, then continue."
        }
        return isBoxOnboarding
            ? "Connect a Box and choose the harness and model for this agent."
            : "Connect your Sai account and choose a cloud computer."
    }

    private var createTitle: String {
        switch mode {
        case .firstAgent: "Set up agent"
        case .cloudOnboarding: isBoxOnboarding ? "Add Box agent" : "Add Sai agent"
        case .newAgent: "Create"
        case .handoff: computer == .sai ? "Continue in Sai" : "Continue in Box"
        }
    }

    private var canCreate: Bool {
        guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        if selectedProvider == .openAICompatible,
           customModel.configuration == nil || customModel.enteredKey.isEmpty { return false }
        if let draft = activeEndpoint {
            guard case .success = draft.parsed else { return false }
            if !draft.usesProduction {
                return draft.hasAvailableKey && (draft.computer == .box ||
                    (saiDiscovery == nil && customSaiMachines.contains { $0.id == customSaiMachine }))
            }
        }
        if isHandoff {
            if computer == .box {
                guard model.hasBoxKey else { return false }
                switch harness {
                case .claudeCode: return BoxAccount.claude != nil
                case .codex: return CodexAccount.executable != nil
                case .deepSeek: return DeepSeekTurn.isAvailable
                case .sai: return false
                }
            }
            return model.hasSaiKey && model.saiMachines.contains { $0.id == saiMachine }
        }
        guard isCloudOnboarding else { return true }
        if isBoxOnboarding { return model.hasBoxKey }
        return model.hasSaiKey && model.saiMachines.contains { $0.id == saiMachine }
    }

    private var activeEndpoint: EndpointDraft? {
        switch cloudComputer {
        case .sai: saiEndpoint
        case .box: boxEndpoint
        case nil: nil
        }
    }

    @ViewBuilder
    private func endpointFields(_ draft: Binding<EndpointDraft>) -> some View {
        let connection = draft.wrappedValue
        let defaultURL = connection.computer == .sai ? AgentEndpoint.saiDefault : AgentEndpoint.boxDefault
        let address = Binding(get: { draft.wrappedValue.address }, set: { value in
            var updated = draft.wrappedValue
            let previousURL = updated.customURL
            updated.address = value
            if updated.customURL != previousURL { updated.key = "" }
            draft.wrappedValue = updated
        })
        TextField("API endpoint", text: address, prompt: Text(defaultURL.absoluteString))
            .help("Leave blank to use production.")
        switch connection.parsed {
        case .failure(let error):
            Text(error.localizedDescription).font(.caption).foregroundStyle(.red)
        case .success(.some):
            if connection.hasSavedKey {
                Label("Endpoint key saved in Keychain", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
            } else {
                SecureField("API key", text: draft.key, prompt: Text("Key for this endpoint"))
            }
        case .success(nil):
            EmptyView()
        }
    }

    private var saiSection: some View {
        let draft = Binding(get: { saiEndpoint }, set: { updated in
            if updated.address != saiEndpoint.address || updated.key != saiEndpoint.key { resetCustomSaiDiscovery() }
            saiEndpoint = updated
        })
        return Section("Sai") {
            if isCloudOnboarding && saiEndpoint.usesProduction {
                CloudTrialCreditsNote("Free trial credits for Sai Computer")
            }
            endpointFields(draft)
            if saiEndpoint.usesProduction {
                if isCloudOnboarding {
                    Link("Open Sai dashboard", destination: URL(string: "https://platform.simular.ai")!)
                }
                KeySetup.sai(model)
                if !isCloudOnboarding || model.hasSaiKey {
                    saiChoices(machines: model.saiMachines, models: model.saiModels,
                               machine: $saiMachine, choice: $saiModel, includesThisMac: !isCloudOnboarding)
                    if isCloudOnboarding, model.saiMachines.isEmpty {
                        if let status = model.saiStatus {
                            Text(status).font(.caption).foregroundStyle(.red)
                        } else {
                            Text("If you need a computer, add it in Sai and refresh here.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        Button("Refresh computers") { Task { await model.refreshSai(production: true) } }
                    }
                }
            } else if saiEndpoint.customURL != nil {
                Button(customSaiMachines.isEmpty ? "Load computers" : "Refresh computers") { loadCustomSaiDiscovery() }
                    .disabled(!saiEndpoint.hasAvailableKey || saiDiscovery != nil)
                if saiDiscovery != nil {
                    ProgressView().controlSize(.small).accessibilityLabel("Loading Sai computers")
                }
                if let customSaiStatus {
                    Text(customSaiStatus).font(.caption).foregroundStyle(.red)
                }
                if !customSaiMachines.isEmpty {
                    saiChoices(machines: customSaiMachines, models: customSaiModels,
                               machine: $customSaiMachine, choice: $customSaiModel)
                }
            }
        }
    }

    @ViewBuilder
    private func saiChoices(machines: [SaiAPI.Machine], models: [SaiAPI.Model], machine: Binding<String>,
                            choice: Binding<String>, includesThisMac: Bool = false) -> some View {
        Picker("Computer", selection: machine) {
            ForEach(machines) { Text($0.name + ($0.online ? "" : " (offline)")).tag($0.id) }
            if includesThisMac { Text("This Mac's computer (coming)").tag(SaiAPI.localMachine) }
            if machine.wrappedValue.isEmpty { Text("Choose a computer").tag("") }
        }
        let allowed = models.filter(\.allowed)
        Picker("Model", selection: choice) {
            ForEach(allowed) { Text($0.optionTitle(recommended: $0.id == "auto")).tag($0.id) }
            if !allowed.contains(where: { $0.id == choice.wrappedValue }) {
                let title = choice.wrappedValue == "auto" ? "Automatic (recommended)" : choice.wrappedValue
                Text("\(title) · Cost unavailable").tag(choice.wrappedValue)
            }
        }
        Text("Model cost tiers show relative Sai credit costs.")
            .font(.caption).foregroundStyle(.secondary)
    }

    private func resetCustomSaiDiscovery() {
        saiDiscovery?.cancel()
        saiDiscovery = nil
        customSaiMachines = []
        customSaiModels = []
        customSaiMachine = ""
        customSaiModel = "auto"
        customSaiStatus = nil
    }

    private func loadCustomSaiDiscovery() {
        guard let url = saiEndpoint.customURL, saiDiscovery == nil else { return }
        guard let key = SaiAPI.key(endpoint: url) ?? (saiEndpoint.enteredKey.isEmpty ? nil : saiEndpoint.enteredKey) else {
            customSaiStatus = "Enter an API key for this endpoint."
            return
        }
        customSaiStatus = nil
        saiDiscovery = Task {
            defer { if !Task.isCancelled { saiDiscovery = nil } }
            do {
                let machines = try await SaiAPI.machines(apiKey: key, endpoint: url)
                let models = (try? await SaiAPI.models(apiKey: key, endpoint: url)) ?? []
                guard !Task.isCancelled else { return }
                customSaiMachines = machines
                customSaiModels = models
                if !machines.contains(where: { $0.id == customSaiMachine }) {
                    customSaiMachine = (machines.first(where: \.online) ?? machines.first)?.id ?? ""
                }
                if customSaiModel != "auto", !models.contains(where: { $0.id == customSaiModel && $0.allowed }) {
                    customSaiModel = "auto"
                }
                if machines.isEmpty { customSaiStatus = "No Sai computers are available for this key." }
            } catch {
                guard !Task.isCancelled else { return }
                customSaiMachines = []
                customSaiModels = []
                customSaiStatus = error.localizedDescription
            }
        }
    }

    private var localSandboxMemoryBytes: UInt64 {
        location == .linuxVM ? (sandboxMemory ?? model.computerMemory).bytes : 0
    }

    private var localOllamaNames: [String] {
        model.ollamaModels.filter { !$0.usesRemoteInference && !Ollama.isCloudReference($0.name) }
            .map { Ollama.normalizedName($0.name) }
    }

    private var ollamaModel: String {
        selectedOllamaModel ?? AppModel.defaultAgentModel
    }

    private var ollamaChoices: [String] {
        var choices = isFirstAgent ? localOllamaNames : model.modelChoices
        for name in [AppModel.defaultAgentModel, Ollama.nemotronBoltE4B, "gemma4"]
        where !choices.contains(where: { Ollama.normalizedName($0) == name }) {
            choices.append(name)
        }
        if let index = choices.firstIndex(where: { Ollama.normalizedName($0) == Ollama.normalizedName(ollamaModel) }) {
            choices[index] = ollamaModel
        } else {
            choices.append(ollamaModel)
        }
        return choices
    }

    private var cloudComputer: CloudComputer? { location == .cloud ? computer : nil }

    private var availableHarnesses: [Harness] { Harness.allowed(in: location.mode(for: .ollama), computer: cloudComputer) }

    private var availableProviders: [ModelProvider] { ModelProvider.allowed(at: location, harness: harness, computer: cloudComputer) }

    private var selectedProvider: ModelProvider {
        let preferred: ModelProvider = switch harness {
        case .claudeCode: .claudeAccount
        case .codex: .codexAccount
        case .deepSeek, .sai: .ollama
        }
        return ModelProvider.fitting(providerOverride ?? preferred, at: location, harness: harness,
                                     computer: cloudComputer) ?? preferred
    }

    private func fitHarness() {
        let choices = availableHarnesses
        if !choices.contains(harness), let first = choices.first { selectHarness(first) }
    }

    private func selectHarness(_ choice: Harness) {
        guard choice != harness else { return }
        harness = choice
        providerOverride = nil
    }

    private func create() {
        guard canCreate else { return }
        let draft = activeEndpoint
        let endpoint: String?
        do {
            endpoint = try draft?.parsed.get() ?? nil
        } catch {
            setupError = error.localizedDescription
            return
        }
        let usesCustomSai = cloudComputer == .sai && endpoint != nil
        let usesCustomModel = harness != .sai && selectedProvider == .openAICompatible
        let customKey = usesCustomModel ? customModel.enteredKey : ""
        let config = AgentConfig(
            name: name.trimmingCharacters(in: .whitespacesAndNewlines), privacy: location.mode(for: selectedProvider), harness: harness,
            provider: selectedProvider,
            ollamaModel: ollamaModel, openRouterModel: openRouterModel,
            saiMachine: usesCustomSai ? customSaiMachine : saiMachine, saiModel: usesCustomSai ? customSaiModel : saiModel,
            cloudComputer: cloudComputer,
            boxName: boxName.trimmingCharacters(in: .whitespaces).isEmpty ? nil : boxName.trimmingCharacters(in: .whitespaces),
            endpoint: endpoint,
            customModel: usesCustomModel ? customModel.configuration : nil)
        do {
            if isFirstAgent {
                try model.completeFirstAgentSetup(config, customModelKey: customKey)
            } else {
                let endpointKey = draft?.hasSavedKey == false ? draft?.enteredKey ?? "" : ""
                try model.createAgent(config, endpointKey: endpointKey, customModelKey: customKey,
                                      selectAfterCreation: !isCloudOnboarding)
            }
        } catch {
            setupError = "Couldn’t save your agent. \(error.localizedDescription)"
            return
        }
        if selectedProvider == .openRouter, harness != .sai, let openRouterZDR {
            model.openRouterRequiresZDR = openRouterZDR
        }
        switch mode {
        case .firstAgent:
            if let sandboxMemory { model.computerMemory = sandboxMemory }
            Task { await model.prepareAndStartSandbox() }
        case let .cloudOnboarding(_, _, finished):
            finished()
        case .newAgent:
            dismiss()
        case .handoff:
            let brief = handoffText.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !brief.isEmpty else {
                setupError = "Add a brief so the cloud agent knows what to continue."
                return
            }
            guard model.send(brief, to: model.agent) else {
                setupError = "The cloud agent was created, but the handoff couldn’t start. Open it from the sidebar."
                return
            }
            dismiss()
        }
    }

    private struct EndpointDraft {
        let computer: CloudComputer
        var address = ""
        var key = ""

        var parsed: Result<String?, Error> { Result { try AgentEndpoint.parse(address, for: computer) } }
        var usesProduction: Bool {
            if case .success(nil) = parsed { return true }
            return false
        }
        var customURL: URL? {
            guard case .success(let value?) = parsed else { return nil }
            return URL(string: value)
        }
        var enteredKey: String { key.trimmingCharacters(in: .whitespacesAndNewlines) }
        var hasSavedKey: Bool {
            guard let customURL else { return false }
            switch computer {
            case .sai: return SaiAPI.hasKey(endpoint: customURL)
            case .box: return BoxAccount.hasKey(for: customURL)
            }
        }
        var hasAvailableKey: Bool { !enteredKey.isEmpty || hasSavedKey }
    }
}

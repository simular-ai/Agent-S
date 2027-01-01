import SwiftUI
import AgentSCore

/// Agent configuration for first launch, cloud onboarding, and the + button.
struct NewAgentSheet: View {
    private enum RunChoice: Hashable {
        case agent(AgentLocation)
        case macOSSandbox

        var location: AgentLocation {
            if case let .agent(location) = self { return location }
            return .linuxVM
        }

        var label: String {
            switch self {
            case .agent(.linuxVM): "Linux Sandbox"
            case let .agent(location): location.displayName
            case .macOSSandbox: "macOS Sandbox"
            }
        }
    }

    enum CloudSetup {
        case sai
        case box(harness: Harness, provider: ModelProvider?)
    }

    enum Mode {
        case firstAgent
        case cloudOnboarding(CloudSetup, back: () -> Void, finished: () -> Void)
        case boxAgent
        case newAgent(AgentLocation)
        /// Continue a local chat on a cloud computer by sending a reviewed brief.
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
    private var isDefaultBoxSetup: Bool {
        if case .boxAgent = mode { return true }
        return false
    }
    private var isBoxOnboarding: Bool { isCloudOnboarding && computer == .box }
    private var showsMacOSSandbox: Bool { runChoice == .macOSSandbox }
    private var location: AgentLocation { runChoice.location }
    @State private var name: String
    @State private var handoffText: String = ""
    @State private var handoffAgentID: UUID?
    @State private var setupError: String?
    @State private var runChoice: RunChoice
    @State private var harness: Harness
    @State private var providerOverride: ModelProvider?
    @State private var codexSandboxMode: CodexSandboxMode = .fullAccess
    @State private var selectedOllamaModel: String?
    @State private var sandboxMemory: LinuxVM.MemoryAllocation?
    @State private var showsOllamaCatalog = false
    @State private var openRouterModel = OpenRouter.suggested[0]
    @State private var accountModels: [String: String] = [:]
    @State private var accountThinkingLevels: [String: [String: String]] = [:]
    @State private var openRouterZDR: Bool?
    @State private var customModel = OpenAICompatibleDraft()
    @State private var cerebras = OpenAICompatibleDraft(provider: .cerebras)
    @State private var saiMachine = ""
    @State private var saiModel = "auto"
    @State private var computer: CloudComputer
    @State private var installedBoxHarnesses: [Harness] = []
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
            _runChoice = State(initialValue: .agent(.linuxVM))
            _computer = State(initialValue: .sai)
            _harness = State(initialValue: .deepSeek)
            _name = State(initialValue: "Agent")
        case let .cloudOnboarding(choice, _, _):
            _runChoice = State(initialValue: .agent(.cloud))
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
        case .boxAgent:
            _runChoice = State(initialValue: .agent(.cloud))
            _computer = State(initialValue: .box)
            _harness = State(initialValue: .claudeCode)
            _name = State(initialValue: "Box Agent")
        case let .newAgent(location):
            _runChoice = State(initialValue: .agent(location))
            _computer = State(initialValue: .sai)
            _harness = State(initialValue: location == .cloud ? .sai : .claudeCode)
            _name = State(initialValue: "Sai")
        case let .handoff(prompt, computer, suggestedName):
            _runChoice = State(initialValue: .agent(.cloud))
            _computer = State(initialValue: computer)
            _harness = State(initialValue: computer == .sai ? .sai : .claudeCode)
            _name = State(initialValue: suggestedName)
            _handoffText = State(initialValue: prompt)
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            if isFirstAgent || isCloudOnboarding || isHandoff || isDefaultBoxSetup {
                VStack(spacing: 8) {
                    if isHandoff || isDefaultBoxSetup {
                        CloudHandoffLogo(computer: computer)
                    } else {
                        SaiAvatar(size: 40)
                    }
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
                if isHandoff { handoffDestinationSection }
                if !isDefaultBoxSetup, !isHandoff || configuresHandoffAgent {
                    Section {
                        if isFirstAgent {
                            if model.macOSVM.supportsSetup {
                                runsPicker
                            } else {
                                Label(runChoice.label, systemImage: location.symbol)
                            }
                        } else {
                            if !showsMacOSSandbox { TextField("Name", text: $name) }
                            if !isCloudOnboarding && !isHandoff {
                                runsPicker
                            }
                        }
                        if showsMacOSSandbox {
                            MacOSVMSetup(vm: model.macOSVM)
                        } else if isFirstAgent {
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
                        } else if !isCloudOnboarding && !isHandoff {
                            Text(configuresNativeCodex
                                 ? "Works in your Mac apps, Terminal, and files."
                                 : location.summary)
                                .font(.caption).foregroundStyle(.secondary)
                            if location == .thisMac {
                                Label(configuresNativeCodex ? "Review desktop actions before approving them."
                                      : "Review each action before approving it.", systemImage: "exclamationmark.shield")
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
                        Text("The selected cloud agent receives this brief. Your local chat and files stay here, and any active local run keeps going.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                if isDefaultBoxSetup {
                    defaultBoxComputerSection
                } else if !showsMacOSSandbox, setsUpComputer, location == .cloud, computer == .box || (!isCloudOnboarding && !isHandoff) {
                    Section("Computer") {
                        if !isBoxOnboarding, !isHandoff {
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
                            if isHandoff {
                                Text("Enter an existing Box name or leave it blank to use your default Box.")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            if boxEndpoint.usesProduction {
                                if isBoxOnboarding, model.hasBoxKey {
                                    Label("Box key saved", systemImage: "checkmark.circle.fill")
                                        .foregroundStyle(.green)
                                } else {
                                    BoxConnectionSettings()
                                }
                            }
                        }
                    }
                }
                if !showsMacOSSandbox, setsUpComputer, harness == .sai {
                    saiSection
                }
                if !showsMacOSSandbox, cloudComputer != .sai, !isHandoff || configuresHandoffAgent {
                    Section("Harness") {
                        Picker("Harness", selection: Binding(get: { harness }, set: selectHarness)) {
                            ForEach(availableHarnesses) { Text($0.displayName).tag($0) }
                        }
                        if configuresNativeCodex {
                            CodexSandboxPicker(selection: $codexSandboxMode)
                        }
                        if isBoxOnboarding || isDefaultBoxSetup {
                            Text("The harness runs on this Mac and controls your Box remotely.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        if location != .linuxVM, harness == .deepSeek, !DeepSeekTurn.isAvailable {
                            DeepSeekInstallHelp()
                        } else if (isBoxOnboarding || isHandoff || isDefaultBoxSetup), computer == .box,
                                  harness == .claudeCode, BoxAccount.claude == nil {
                            Link("Install Claude Code on this Mac", destination: URL(string: "https://code.claude.com/docs/en/setup")!)
                        } else if (isBoxOnboarding || isHandoff || isDefaultBoxSetup), computer == .box,
                                  harness == .codex, CodexAccount.executable == nil {
                            Link("Install Codex on this Mac", destination: URL(string: "https://learn.chatgpt.com/docs/cli")!)
                        }
                    }
                }
                if !showsMacOSSandbox, harness != .sai, !isHandoff || configuresHandoffAgent {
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
                        } else if selectedProvider == .cerebras {
                            CerebrasFields(draft: $cerebras)
                        } else if selectedProvider == .openAICompatible {
                            OpenAICompatibleFields(draft: $customModel, harness: harness)
                            DisclosureGroup("Advanced") { OpenAICompatibleTokenFields(draft: $customModel) }
                        } else if let notice = selectedProvider.accountDataNotice {
                            let provider = selectedProvider
                            AccountModelPicker(route: .init(provider: provider, inSandbox: location == .linuxVM), selection: Binding(
                                get: { accountModels[provider.rawValue] ?? "" },
                                set: { accountModels[provider.rawValue] = $0.isEmpty ? nil : $0 }
                            ), thinkingLevel: Binding(
                                get: { accountThinkingLevels[provider.rawValue]?[accountModels[provider.rawValue] ?? ""] ?? "" },
                                set: { accountThinkingLevels[provider.rawValue, default: [:]][accountModels[provider.rawValue] ?? ""] = $0.isEmpty ? nil : $0 }
                            ))
                            if let billing = selectedProvider.accountBillingLabel {
                                LabeledContent("Billing", value: billing)
                            }
                            Text("If needed, sign in after creating the agent. \(notice)")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                if !showsMacOSSandbox, !isFirstAgent, !isCloudOnboarding, !isHandoff, !isDefaultBoxSetup {
                    Section {
                        Text("A new agent starts with its own chat and harness session.")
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
            if !showsMacOSSandbox || !isFirstAgent {
                Divider()
                footer
            }
        }

        .frame(minWidth: isDefaultBoxSetup ? nil : 520, idealWidth: 520, maxWidth: 520)
        .frame(minHeight: isDefaultBoxSetup || isFirstAgent || isCloudOnboarding ? nil : 600, idealHeight: 600,
               maxHeight: isDefaultBoxSetup ? .infinity : isFirstAgent || isCloudOnboarding ? 620 : 600)
        .sheet(isPresented: $showsOllamaCatalog) {
            OllamaCatalogView(selection: Binding(get: { ollamaModel }, set: { selectedOllamaModel = $0 }))
        }
        .onChange(of: computer) { _, _ in fitHarness() }
        .onChange(of: location) { _, _ in fitHarness() }
        .onChange(of: runChoice) { _, choice in
            if choice == .macOSSandbox { model.macOSVM.open() }
        }
        .onAppear {
            if isHandoff { handoffAgentID = savedHandoffAgents.first?.id }
            if isDefaultBoxSetup {
                installedBoxHarnesses = BoxAccount.installedHarnesses
                if let first = installedBoxHarnesses.first { selectHarness(first) }
            }
        }
        .onChange(of: model.saiMachines) { _, machines in
            if saiMachine.isEmpty || (isHandoff && !machines.contains { $0.id == saiMachine }) {
                saiMachine = (machines.first(where: \.online) ?? machines.first)?.id ?? ""
            }
        }
        .task(id: setsUpComputer && harness != .sai && selectedProvider == .ollama) {
            if setsUpComputer, harness != .sai, selectedProvider == .ollama { await model.refreshOllama() }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            if isDefaultBoxSetup { installedBoxHarnesses = BoxAccount.installedHarnesses }
            if setsUpComputer, harness != .sai, selectedProvider == .ollama, !model.ollamaReady {
                Task { await model.refreshOllama() }
            }
        }
        // Sai's computers are looked up (which reads the Sai key) only once a Sai agent is chosen.
        .task(id: setsUpComputer && harness == .sai && saiEndpoint.usesProduction && model.hasSaiKey) {
            guard setsUpComputer, harness == .sai, saiEndpoint.usesProduction, model.hasSaiKey else { return }
            await model.refreshSai(production: true)
            if saiMachine.isEmpty {
                saiMachine = model.saiMachines.first(where: \.online)?.id ?? model.saiMachines.first?.id ?? ""
            }
        }
        .onDisappear { resetCustomSaiDiscovery() }
    }

    private var footer: some View {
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
                if !isFirstAgent, !isDefaultBoxSetup {
                    Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                }
            }
            if !showsMacOSSandbox {
                Button(createTitle) { create() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(!canCreate)
            }
        }
        .padding(12)
    }

    private var runsPicker: some View {
        Picker("Runs", selection: $runChoice) {
            runOption(.agent(.linuxVM))
            if model.macOSVM.supportsSetup {
                runOption(.macOSSandbox)
            }
            if !isFirstAgent {
                runOption(.agent(.thisMac))
                runOption(.agent(.cloud))
            }
        }
        .pickerStyle(.menu)
    }

    private func runOption(_ choice: RunChoice) -> some View {
        Label(choice.label, systemImage: choice.location.symbol).tag(choice)
    }

    private var defaultBoxComputerSection: some View {
        Section("Private Cloud Computer") {
            if let box = model.boxComputer {
                LabeledContent("Box", value: box.name)
                if let status = box.status { LabeledContent("Status", value: status) }
                if let credits = box.creditsRemaining {
                    LabeledContent("Credits left", value: credits.formatted())
                }
                Link("Open Box", destination: box.url ?? Box.portal)
            } else if model.boxStatusChecked {
                Text("Your Box is unavailable. Check your computer at box.simular.ai.")
                    .foregroundStyle(.secondary)
                Link("Open box.simular.ai", destination: Box.portal)
            } else {
                ProgressView("Checking for your Box…").controlSize(.small)
            }
        }
    }

    private var setupTitle: String {
        if isDefaultBoxSetup { return "Connect a harness and model" }
        if isFirstAgent { return "Set up your first agent" }
        if isHandoff { return computer == .sai ? "Continue in Sai" : "Continue in Box" }
        return isBoxOnboarding ? "Set up Simular Box" : "Set up Sai"
    }

    private var setupSubtitle: String {
        if isDefaultBoxSetup { return "Box Agent works on a private cloud computer that you own." }
        if isFirstAgent { return "The open-source agent that uses apps and websites on its own private desktop." }
        if isHandoff {
            return "Choose a computer and review the brief before sending it."
        }
        return isBoxOnboarding
            ? "Connect a Box and choose the harness and model for this agent."
            : "Connect your Sai account and choose a cloud computer."
    }

    private var createTitle: String {
        switch mode {
        case .firstAgent: "Set up agent"
        case .cloudOnboarding: isBoxOnboarding ? "Add Box agent" : "Add Sai agent"
        case .boxAgent: "Create Box Agent"
        case .newAgent: "Create"
        case .handoff: computer == .sai ? "Continue in Sai" : "Continue in Box"
        }
    }

    private var savedHandoffAgents: [AgentSession] {
        model.agents.filter { session in
            guard session.config.computer == computer else { return false }
            if computer == .box { return true }
            return !session.config.saiMachine.isEmpty && session.config.saiMachine != SaiAPI.localMachine
        }
    }

    private var setsUpComputer: Bool { !isHandoff || handoffAgentID == nil }

    private var matchingHandoffAgent: AgentSession? {
        guard isHandoff, handoffAgentID == nil, let draft = activeEndpoint,
              case .success = draft.parsed else { return nil }
        let machine = draft.usesProduction ? saiMachine : customSaiMachine
        guard computer == .box || (!machine.isEmpty && machine != SaiAPI.localMachine) else { return nil }
        let defaultURL = computer == .sai ? AgentEndpoint.saiDefault : AgentEndpoint.boxDefault
        let target = TaskComputerID(location: .cloud, computer: computer, endpoint: draft.customURL ?? defaultURL,
                                    machine: machine, box: boxName)
        return savedHandoffAgents.first { $0.config.taskComputerID == target }
    }

    private var configuresHandoffAgent: Bool { setsUpComputer && matchingHandoffAgent == nil }

    private var handoffDestinationSection: some View {
        Section("Destination") {
            Picker("Connection", selection: Binding(
                get: { handoffAgentID },
                set: {
                    handoffAgentID = $0
                    setupError = nil
                }
            )) {
                ForEach(savedHandoffAgents) { session in
                    Text(handoffDestinationLabel(session)).tag(Optional(session.id))
                }
                Text("Connect a computer…").tag(nil as UUID?)
            }
            if let matchingHandoffAgent {
                Text("This computer is already connected. The brief goes to \(matchingHandoffAgent.config.name).")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func handoffDestinationLabel(_ session: AgentSession) -> String {
        let config = session.config
        let machine: String
        switch config.taskComputerID {
        case let .sai(endpoint, id):
            machine = (endpoint == AgentEndpoint.saiDefault ? model.saiMachines.first { $0.id == id }?.name : nil) ?? id
        case let .box(_, name):
            machine = name ?? "Default Simular Box"
        default:
            return config.name
        }
        let endpoint = config.endpoint.map { " · \($0)" } ?? ""
        return "\(config.name) · \(machine)\(endpoint)"
    }

    private var handoffBrief: String { handoffText.trimmingCharacters(in: .whitespacesAndNewlines) }

    private var canCreate: Bool {
        guard !showsMacOSSandbox else { return false }
        if isHandoff {
            guard !handoffBrief.isEmpty else { return false }
            if let handoffAgentID { return savedHandoffAgents.contains { $0.id == handoffAgentID } }
            if matchingHandoffAgent != nil { return true }
        }
        guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        if selectedProvider.usesOpenAICompatibleProxy,
           selectedConnection.configuration == nil || selectedConnection.enteredKey.isEmpty { return false }
        if isDefaultBoxSetup {
            return model.defaultBoxAgent == nil && model.hasBoxKey && model.boxComputer != nil
                && installedBoxHarnesses.contains(harness) && BoxAccount.installedHarnesses.contains(harness)
                && (selectedProvider != .openRouter || model.hasOpenRouterKey)
        }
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
        if isDefaultBoxSetup { return nil }
        return switch cloudComputer {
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
                               machine: $saiMachine, choice: $saiModel,
                               includesThisMac: !isCloudOnboarding && !isHandoff)
                    if (isHandoff && model.hasSaiKey) || (isCloudOnboarding && model.saiMachines.isEmpty) {
                        if let status = model.saiStatus {
                            Text(status).font(.caption).foregroundStyle(.red)
                        } else if model.saiMachines.isEmpty {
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
        if !isHandoff || configuresHandoffAgent {
            saiModelChoices(models, choice: choice)
        }
    }

    @ViewBuilder
    private func saiModelChoices(_ models: [SaiAPI.Model], choice: Binding<String>) -> some View {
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

    private var configuresNativeCodex: Bool { location == .thisMac && harness == .codex }

    private var cloudComputer: CloudComputer? { location == .cloud ? computer : nil }

    private var availableHarnesses: [Harness] { Harness.allowed(in: location.mode(for: .ollama), computer: cloudComputer) }

    private var availableProviders: [ModelProvider] { ModelProvider.allowed(at: location, harness: harness, computer: cloudComputer) }

    private var selectedConnection: OpenAICompatibleDraft {
        selectedProvider == .cerebras ? cerebras : customModel
    }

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
        if isHandoff {
            if let handoffAgentID {
                guard let session = savedHandoffAgents.first(where: { $0.id == handoffAgentID }) else { return }
                continueHandoff(to: session)
                return
            }
            if let matchingHandoffAgent {
                continueHandoff(to: matchingHandoffAgent, endpointKey: activeEndpoint?.enteredKey ?? "")
                return
            }
        }
        let draft = activeEndpoint
        let endpoint: String?
        do {
            endpoint = try draft?.parsed.get() ?? nil
        } catch {
            setupError = error.localizedDescription
            return
        }
        let usesCustomSai = cloudComputer == .sai && endpoint != nil
        let customKey = selectedProvider.usesOpenAICompatibleProxy ? selectedConnection.enteredKey : ""
        let config = AgentConfig(
            name: name.trimmingCharacters(in: .whitespacesAndNewlines), privacy: location.mode(for: selectedProvider), harness: harness,
            provider: selectedProvider,
            ollamaModel: ollamaModel, openRouterModel: openRouterModel,
            saiMachine: usesCustomSai ? customSaiMachine : saiMachine, saiModel: usesCustomSai ? customSaiModel : saiModel,
            cloudComputer: cloudComputer,
            boxName: boxName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? nil : boxName.trimmingCharacters(in: .whitespacesAndNewlines),
            endpoint: endpoint,
            customModel: selectedProvider == .openAICompatible ? customModel.configuration : nil,
            cerebrasModel: selectedProvider == .cerebras ? cerebras.configuration?.model : nil,
            accountModels: accountModels.isEmpty ? nil : accountModels,
            accountThinkingLevels: accountThinkingLevels.isEmpty ? nil : accountThinkingLevels,
            codexSandboxMode: configuresNativeCodex ? codexSandboxMode : nil,
            isDefaultBoxAgent: isDefaultBoxSetup ? true : nil)
        let newAgent: AgentSession?
        do {
            if isFirstAgent {
                try model.completeFirstAgentSetup(config, customModelKey: customKey)
                newAgent = nil
            } else {
                let endpointKey = draft?.hasSavedKey == false ? draft?.enteredKey ?? "" : ""
                newAgent = try model.createAgent(config, endpointKey: endpointKey, customModelKey: customKey,
                                                 selectAfterCreation: !isCloudOnboarding && !isHandoff)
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
        case .boxAgent:
            break
        case .newAgent:
            dismiss()
        case .handoff:
            if let newAgent {
                handoffAgentID = newAgent.id
                continueHandoff(to: newAgent)
            }
        }
    }

    private func continueHandoff(to session: AgentSession, endpointKey: String = "") {
        if session.isRunning || session.isStopping || session.isSendingSteering {
            setupError = "\(session.config.name) is busy. Try again when it finishes."
            return
        }
        if !endpointKey.isEmpty {
            do {
                try model.ensureEndpointKey(for: session.config, enteredKey: endpointKey)
            } catch {
                setupError = error.localizedDescription
                return
            }
        }
        if let blocker = model.chatBlocker(for: session) {
            setupError = blocker
            return
        }
        guard model.send(handoffBrief, to: session, isHandoff: true) else {
            setupError = "Couldn’t start the handoff. Check the connection and try again."
            return
        }
        dismiss()
        model.select(session)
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

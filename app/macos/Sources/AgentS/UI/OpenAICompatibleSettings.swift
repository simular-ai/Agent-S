import SwiftUI
import AgentSCore

struct OpenAICompatibleDraft {
    var baseURL = ""
    var modelID = ""
    var apiKey = ""
    var contextTokens = ""
    var outputTokens = ""

    init(_ saved: OpenAICompatibleModel? = nil, provider: ModelProvider = .openAICompatible) {
        if provider == .cerebras {
            baseURL = Cerebras.baseURL
            modelID = saved?.model ?? Cerebras.defaultModel
            return
        }
        guard let saved else { return }
        baseURL = saved.baseURL.absoluteString
        modelID = saved.model
        contextTokens = saved.limits?.contextTokens.map { String($0) } ?? ""
        outputTokens = saved.limits?.outputTokens.map { String($0) } ?? ""
    }

    var validation: Result<OpenAICompatibleModel, Error>? {
        guard !baseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !modelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        return Result {
            let context = try parseTokenCount(contextTokens)
            let output = try parseTokenCount(outputTokens)
            let limits = context == nil && output == nil ? nil : ModelTokenLimits(contextTokens: context, outputTokens: output)
            return try OpenAICompatibleModel(baseURL: baseURL, model: modelID, limits: limits)
        }
    }

    var configuration: OpenAICompatibleModel? {
        guard case .success(let model)? = validation else { return nil }
        return model
    }

    var enteredKey: String { apiKey.trimmingCharacters(in: .whitespacesAndNewlines) }

    var connection: OpenAICompatibleModel? { try? OpenAICompatibleModel(baseURL: baseURL, model: modelID) }

    mutating func clearTokenLimits() {
        contextTokens = ""
        outputTokens = ""
    }

    private func parseTokenCount(_ input: String) throws -> Int? {
        let value = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !value.isEmpty else { return nil }
        guard let count = Int(value), count > 0 else { throw InvalidTokenCount() }
        return count
    }

    private struct InvalidTokenCount: LocalizedError {
        var errorDescription: String? { "Enter token limits as positive whole numbers." }
    }
}

struct OpenAICompatibleFields: View {
    @Binding var draft: OpenAICompatibleDraft
    let harness: Harness
    var canReuseKey = false

    var body: some View {
        TextField("Base URL", text: Binding(get: { draft.baseURL }, set: { address in
            if address != draft.baseURL {
                draft.apiKey = ""
                draft.clearTokenLimits()
            }
            draft.baseURL = address
        }), prompt: Text("https://your-server.example/v1"))
        TextField("Model ID", text: Binding(get: { draft.modelID }, set: { model in
            if model != draft.modelID { draft.clearTokenLimits() }
            draft.modelID = model
        }), prompt: Text("Model name from your provider"))
        SecureField("API key", text: $draft.apiKey, prompt: Text(canReuseKey ? "Keep saved key" : "Required"))
            .help("For endpoints without authentication, enter a placeholder key.")
        Text(harness == .codex
             ? "Prompts and tool results go to this endpoint. Codex uses the OpenAI Responses API."
             : "Prompts and tool results go to this endpoint. DeepSeek Harness uses OpenAI Chat Completions.")
            .font(.caption).foregroundStyle(.secondary)
        if case .failure(let error)? = draft.validation {
            Text(error.localizedDescription).font(.caption).foregroundStyle(.red)
        }
    }
}

struct CerebrasFields: View {
    @Binding var draft: OpenAICompatibleDraft
    var canReuseKey = false

    var body: some View {
        TextField("Model ID", text: $draft.modelID, prompt: Text(Cerebras.defaultModel))
        SecureField("API key", text: $draft.apiKey, prompt: Text(canReuseKey ? "Keep saved key" : "Required"))
        Text("Zero Data Retention (ZDR) applies to inference inputs and outputs under Cerebras’s policy. Cerebras automatically caches processed prompt prefixes in memory for up to one hour.")
            .font(.caption).foregroundStyle(.secondary)
        HStack {
            Link("Privacy policy", destination: URL(string: "https://www.cerebras.ai/privacy-policy")!)
            Link("Prompt caching", destination: URL(string: "https://inference-docs.cerebras.ai/capabilities/prompt-caching")!)
        }
        .font(.caption)
        if case .failure(let error)? = draft.validation {
            Text(error.localizedDescription).font(.caption).foregroundStyle(.red)
        }
    }
}

struct OpenAICompatibleTokenFields: View {
    @Binding var draft: OpenAICompatibleDraft

    var body: some View {
        TextField("Context window (tokens)", text: $draft.contextTokens, prompt: Text("Automatic"))
        TextField("Max output (tokens)", text: $draft.outputTokens, prompt: Text("Automatic"))
        Text("Leave fields blank to use automatic token limits.")
            .font(.caption).foregroundStyle(.secondary)
    }
}

struct OpenAICompatibleSettings: View {
    @EnvironmentObject private var model: AppModel
    @State private var draft = OpenAICompatibleDraft()
    @State private var status: String?
    @State private var saveFailed = false

    private var canReuseKey: Bool {
        guard model.hasCustomModelKey, let saved = model.customModel, let edited = draft.connection else { return false }
        return saved.baseURL == edited.baseURL
    }

    private var matchesSavedModel: Bool {
        guard canReuseKey, let saved = model.customModel, let edited = draft.connection else { return false }
        return saved.model == edited.model
    }

    var body: some View {
        Section(model.provider == .cerebras ? "Cerebras (ZDR)" : "OpenAI-compatible model") {
            if model.provider == .cerebras {
                CerebrasFields(draft: $draft, canReuseKey: canReuseKey)
            } else {
                OpenAICompatibleFields(draft: $draft, harness: model.harness, canReuseKey: canReuseKey)
                DisclosureGroup("Advanced") {
                    OpenAICompatibleTokenFields(draft: $draft)
                    if matchesSavedModel, let saved = model.customModel {
                        modelLimits(saved)
                    }
                }
            }
            HStack {
                Button("Save connection", action: save)
                    .disabled(draft.configuration == nil || (!canReuseKey && draft.enteredKey.isEmpty) || model.agent.isRunning)
                if canReuseKey {
                    Button("Remove key") {
                        model.removeCustomModelKey()
                        draft.apiKey = ""
                        status = nil
                    }
                    .disabled(model.agent.isRunning)
                }
            }
            if let status {
                Text(status).font(.caption).foregroundStyle(saveFailed ? Color.red : .secondary)
            }
        }
        .onAppear {
            draft = OpenAICompatibleDraft(model.customModel, provider: model.provider)
        }
        .task(id: model.hasCustomModelKey ? model.customModel : nil) {
            if model.hasCustomModelKey { await model.refreshCustomModelLimits(force: false) }
        }
    }

    @ViewBuilder
    private func modelLimits(_ saved: OpenAICompatibleModel) -> some View {
        let reported = model.customModelLimits
        let combined = ModelTokenLimits(contextTokens: saved.limits?.contextTokens ?? reported?.contextTokens,
                                        outputTokens: saved.limits?.outputTokens ?? reported?.outputTokens)
        let resolved = ModelTokenLimits.resolve(combined, for: .openAICompatible)
        LabeledContent("Active context window", value: limitLabel(resolved.contextTokens,
                                                                  manual: saved.limits?.contextTokens,
                                                                  reported: reported?.contextTokens))
        LabeledContent("Active max output", value: limitLabel(resolved.outputTokens,
                                                              manual: saved.limits?.outputTokens,
                                                              reported: reported?.outputTokens))
        HStack(spacing: 8) {
            Button("Refresh model limits") { Task { await model.refreshCustomModelLimits() } }
                .disabled(model.isRefreshingCustomModelLimits)
            if model.isRefreshingCustomModelLimits {
                ProgressView().controlSize(.small).accessibilityLabel("Refreshing model limits")
            }
        }
        if let status = model.customModelLimitStatus {
            Text(status).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func limitLabel(_ count: Int, manual: Int?, reported: Int?) -> String {
        let source = count == manual ? "Manual" : count == reported ? "Provider" : "Default"
        return "\(count.formatted()) tokens · \(source)"
    }

    private func save() {
        guard let config = draft.configuration, !model.agent.isRunning else { return }
        let refreshAfterKeyChange = model.customModel == config && !draft.enteredKey.isEmpty
        do {
            try model.saveCustomModel(config, apiKey: draft.enteredKey)
            draft = OpenAICompatibleDraft(config, provider: model.provider)
            status = "Connection saved."
            saveFailed = false
            if refreshAfterKeyChange { Task { await model.refreshCustomModelLimits(force: false) } }
        } catch {
            status = error.localizedDescription
            saveFailed = true
        }
    }
}

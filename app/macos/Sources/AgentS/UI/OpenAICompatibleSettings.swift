import SwiftUI
import AgentSCore

struct OpenAICompatibleDraft {
    var baseURL = ""
    var modelID = ""
    var apiKey = ""

    var validation: Result<OpenAICompatibleModel, Error>? {
        guard !baseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !modelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        return Result { try OpenAICompatibleModel(baseURL: baseURL, model: modelID) }
    }

    var configuration: OpenAICompatibleModel? {
        guard case .success(let model)? = validation else { return nil }
        return model
    }

    var enteredKey: String { apiKey.trimmingCharacters(in: .whitespacesAndNewlines) }
}

struct OpenAICompatibleFields: View {
    @Binding var draft: OpenAICompatibleDraft
    let harness: Harness
    var canReuseKey = false

    var body: some View {
        TextField("Base URL", text: Binding(get: { draft.baseURL }, set: { address in
            if address != draft.baseURL { draft.apiKey = "" }
            draft.baseURL = address
        }), prompt: Text("https://your-server.example/v1"))
        TextField("Model ID", text: $draft.modelID, prompt: Text("Model name from your provider"))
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

struct OpenAICompatibleSettings: View {
    @EnvironmentObject private var model: AppModel
    @State private var draft = OpenAICompatibleDraft()
    @State private var status: String?
    @State private var saveFailed = false

    private var canReuseKey: Bool {
        guard model.hasCustomModelKey, let saved = model.customModel, let edited = draft.configuration else { return false }
        return saved.baseURL == edited.baseURL
    }

    var body: some View {
        Section("OpenAI-compatible model") {
            OpenAICompatibleFields(draft: $draft, harness: model.harness, canReuseKey: canReuseKey)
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
            if let saved = model.customModel {
                draft = OpenAICompatibleDraft(baseURL: saved.baseURL.absoluteString, modelID: saved.model)
            }
        }
    }

    private func save() {
        guard let config = draft.configuration, !model.agent.isRunning else { return }
        do {
            try model.saveCustomModel(baseURL: config.baseURL.absoluteString, model: config.model, apiKey: draft.enteredKey)
            draft = OpenAICompatibleDraft(baseURL: config.baseURL.absoluteString, modelID: config.model)
            status = "Connection saved."
            saveFailed = false
        } catch {
            status = error.localizedDescription
            saveFailed = true
        }
    }
}

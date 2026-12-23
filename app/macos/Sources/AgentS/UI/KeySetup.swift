import SwiftUI
import AppKit

/// Getting an API key in without leaving the screen: open the page that makes one, paste it,
/// done. Used wherever a key is needed (Sai, box, OpenRouter).
struct KeySetup: View {
    let service: String
    /// What a key starts with, to catch a wrong paste ("sapi_", "cb_", "sk-or-").
    let prefix: String
    let page: URL
    /// What to click on that page, in a few words.
    let howTo: String
    let hasKey: Bool
    let save: (String) async -> Bool
    let remove: () -> Void
    var validate: ((String) async -> String?)? = nil
    var onSaved: () -> Void = {}
    var showsHeading = true

    @State private var entered = ""
    @State private var status: String?
    @State private var saving = false

    var body: some View {
        if hasKey {
            LabeledContent("\(service) key") {
                HStack(spacing: 8) {
                    Label("Saved in Keychain", systemImage: "checkmark.circle.fill")
                        .foregroundStyle(.green).labelStyle(.titleAndIcon)
                    Button("Remove", action: remove)
                }
            }
        } else {
            VStack(alignment: .leading, spacing: 10) {
                if showsHeading { Text("Connect \(service)").font(.callout.weight(.semibold)) }
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    step(1)
                    VStack(alignment: .leading, spacing: 4) {
                        Button(service == "OpenRouter" ? "Get an OpenRouter key" : "Get a \(service) key") { NSWorkspace.shared.open(page) }
                            .buttonStyle(.borderedProminent).tint(Theme.accent)
                        Text(howTo).font(.caption).foregroundStyle(.secondary)
                    }
                }
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    step(2)
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Button("Paste key") { paste() }
                                .disabled(saving)
                            Text("or").font(.caption).foregroundStyle(.secondary)
                            SecureField("\(prefix)…", text: $entered).onSubmit { commit(entered) }
                            Button("Save") { commit(entered) }
                                .disabled(entered.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || saving)
                        }
                        if let status { Text(status).font(.caption).foregroundStyle(.red) }
                        Text("It's kept in this Mac's Keychain.").font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            .padding(.vertical, 4)
        }
    }

    private func step(_ number: Int) -> some View {
        Text("\(number)")
            .font(.caption.weight(.bold)).foregroundStyle(Theme.onAccent)
            .frame(width: 20, height: 20)
            .background(Circle().fill(Theme.accent))
    }

    private func paste() {
        let text = NSPasteboard.general.string(forType: .string)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !text.isEmpty else { status = "The clipboard is empty: copy the key first."; return }
        commit(text)
    }

    private func commit(_ key: String) {
        guard !saving else { return }
        let key = key.trimmingCharacters(in: .whitespacesAndNewlines)
        guard key.hasPrefix(prefix) else {
            status = "That doesn't look like a \(service) key (they start with \(prefix))."
            return
        }
        saving = true
        Task {
            defer { saving = false }
            if let error = await validate?(key) {
                status = error
                return
            }
            guard await save(key) else {
                status = "Couldn’t save the key to the Keychain."
                return
            }
            entered = ""
            status = nil
            onSaved()
        }
    }
}

extension KeySetup {
    /// The three keys the app can use, configured once.
    static func sai(_ model: AppModel) -> KeySetup {
        KeySetup(service: "Sai", prefix: "sapi_", page: URL(string: "https://platform.simular.ai/api-keys")!,
                 howTo: "Sign in, click Create key, then copy it (it's shown once).",
                 hasKey: model.hasSaiKey, save: { await model.saveSaiKey($0) }, remove: { model.removeSaiKey() })
    }

    static func box(_ model: AppModel) -> KeySetup {
        KeySetup(service: "Simular Box", prefix: "cb_", page: URL(string: "https://box.simular.ai/access")!,
                 howTo: "Sign in, click Create key under Keys and devices, then copy it (it's shown once).",
                 hasKey: BoxAccount.hasLegacyKey, save: { model.saveBoxKey($0) }, remove: { model.removeBoxKey() })
    }

    static func openRouter(_ model: AppModel, replacing: Bool = false,
                           onSaved: @escaping () -> Void = {}) -> some View {
        let manual = KeySetup(service: "OpenRouter", prefix: "sk-or-", page: URL(string: "https://openrouter.ai/keys")!,
                 howTo: "Sign in, click Create Key, then copy it. Setting a credit limit on it is a good idea.",
                 hasKey: model.hasOpenRouterKey && !replacing,
                 save: { model.saveOpenRouterKey($0) }, remove: { model.removeOpenRouterKey() },
                 validate: replacing ? validateOpenRouterKey : nil, onSaved: onSaved, showsHeading: false)
        return OpenRouterConnect(model: model, replacing: replacing, manual: manual, onSaved: onSaved)
    }

    private static func validateOpenRouterKey(_ key: String) async -> String? {
        do {
            _ = try await OpenRouter.keyUsage(using: key)
            return nil
        } catch OpenRouterKeyUsageError.rejectedKey {
            return "OpenRouter didn’t accept this key. Check what you copied or create a new key."
        } catch {
            return "Couldn’t verify the key with OpenRouter. Try again."
        }
    }
}

private struct OpenRouterConnect: View {
    @ObservedObject var model: AppModel
    let replacing: Bool
    let manual: KeySetup
    let onSaved: () -> Void
    @State private var attempt: UUID?
    @State private var status: String?

    var body: some View {
        if manual.hasKey {
            manual
        } else {
            VStack(alignment: .leading, spacing: 8) {
                if attempt != nil {
                    HStack {
                        ProgressView("Waiting for OpenRouter…").controlSize(.small)
                        Button("Cancel") { attempt = nil }
                    }
                } else {
                    Button("Connect OpenRouter") {
                        status = nil
                        attempt = UUID()
                    }
                    .buttonStyle(.borderedProminent).tint(Theme.accent)
                    .disabled(model.isConnectingOpenRouter)
                }
                Text("Approve access in your browser to create a key for Agent S. Usage is billed to your OpenRouter account.")
                    .font(.caption).foregroundStyle(.secondary)
                if let status { Text(status).font(.caption).foregroundStyle(.red) }
                DisclosureGroup("Enter an API key manually") {
                    manual
                }
                .disabled(model.isConnectingOpenRouter)
            }
            .padding(.vertical, 4)
            .task(id: attempt) { [attempt] in
                guard let attempt else { return }
                defer { if self.attempt == attempt { self.attempt = nil } }
                do {
                    try await model.connectOpenRouter(replacing: replacing)
                    onSaved()
                } catch {
                    guard !Task.isCancelled, !(error is CancellationError) else { return }
                    status = (error as? OpenRouterOAuth.Failure)?.errorDescription
                        ?? "Couldn’t connect to OpenRouter. Try again."
                }
            }
        }
    }
}

struct OpenRouterKeyRecovery: View {
    @EnvironmentObject private var model: AppModel
    @State private var saved = false

    var body: some View {
        if saved {
            Label("OpenRouter key saved. Send your message again.", systemImage: "checkmark.circle.fill")
                .font(.callout)
                .foregroundStyle(.green)
        } else {
            KeySetup.openRouter(model, replacing: true) { saved = true }
        }
    }
}

/// A custom endpoint is fixed for the agent. Its key can be replaced if the server rotates it.
struct EndpointKeySettings: View {
    @EnvironmentObject private var model: AppModel
    let endpoint: String
    let hasKey: Bool
    var onSaved: () -> Void = {}
    @State private var key = ""
    @State private var replacing = false
    @State private var saveFailed = false

    var body: some View {
        LabeledContent("API endpoint") { Text(endpoint).textSelection(.enabled) }
        if hasKey, !replacing {
            LabeledContent("API key") {
                HStack(spacing: 8) {
                    Label("Saved in Keychain", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
                    Button("Replace…") { replacing = true }.disabled(model.agent.isRunning)
                    Button("Remove") { model.removeSelectedEndpointKey() }
                        .disabled(model.agent.isRunning)
                        .help("Remove the key used by agents on this endpoint.")
                }
            }
        } else {
            SecureField("API key", text: $key, prompt: Text("Key for this endpoint"))
            HStack {
                Button("Save key", action: save)
                    .disabled(key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || model.agent.isRunning)
                if replacing {
                    Button("Cancel") {
                        key = ""
                        replacing = false
                        saveFailed = false
                    }
                }
            }
            if replacing {
                Text("The new key applies to agents using this endpoint.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if saveFailed {
                Text("Couldn’t save the endpoint key in Keychain.").font(.caption).foregroundStyle(.red)
            }
        }
    }

    private func save() {
        guard model.saveSelectedEndpointKey(key) else { saveFailed = true; return }
        key = ""
        replacing = false
        saveFailed = false
        onSaved()
    }
}

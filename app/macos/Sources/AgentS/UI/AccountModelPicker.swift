import SwiftUI
import AgentSCore

struct AccountModelPicker: View {
    let route: AppModel.AccountRoute
    @Binding var selection: String
    @State private var showsCatalog = false

    var body: some View {
        LabeledContent("Model") {
            Button { showsCatalog = true } label: {
                HStack {
                    Text(AccountModelPicker.title(for: selection))
                    Image(systemName: "chevron.up.chevron.down").font(.caption)
                }
            }
            .accessibilityLabel("Model")
            .accessibilityValue(Self.title(for: selection))
        }
        .sheet(isPresented: $showsCatalog) { AccountModelCatalogSheet(route: route, selection: $selection) }
    }

    static func title(for model: String) -> String {
        if model.isEmpty { return "Automatic" }
        return ["sonnet", "opus", "haiku", "fable"].contains(model) ? model.capitalized : model
    }
}

struct AccountModelCatalogSheet: View {
    @EnvironmentObject private var app: AppModel
    @Environment(\.dismiss) private var dismiss
    let route: AppModel.AccountRoute
    @Binding var selection: String
    private enum LoadState {
        case loading, unavailable, failed
        case loaded(AccountModelCatalog)
    }

    @State private var state: LoadState = .loading
    @State private var query = ""
    @State private var showsEditor = false
    @State private var refresh = 0

    private var harnessName: String { route.provider == .codexAccount ? "Codex" : "Claude Code" }
    private var unavailableReason: String? { app.accountCatalogUnavailableReason(for: route) }

    private struct LoadKey: Equatable {
        let route: AppModel.AccountRoute
        let unavailableReason: String?
        let refresh: Int
    }

    private var catalog: HarnessModelCatalog? {
        if case let .loaded(catalog) = state { return catalog.modelCatalog }
        return nil
    }

    private var signInDescription: String? {
        guard case let .loaded(catalog) = state else { return nil }
        let account = route.provider == .codexAccount ? "ChatGPT" : "Claude"
        switch catalog.signIn {
        case .signedIn: return "Signed in to \(account)."
        case .signedOut: return "Signed out of \(account). Sign in to check which models your account can use."
        case .unknown: return "Couldn’t check \(account) sign-in."
        }
    }

    private var loading: Bool {
        if case .loading = state { return true }
        return false
    }

    private var models: [HarnessModelCatalog.Model] {
        let rows = catalog?.models ?? []
        let search = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !search.isEmpty else { return rows }
        return rows.filter {
            [$0.name, $0.id, $0.modelID, $0.description].contains { $0.localizedStandardContains(search) }
        }
    }

    private var automaticDescription: String {
        if let model = catalog?.defaultModel {
            if route.provider == .claudeAccount { return model.description }
            return "Uses your Codex settings. Codex reports \(model.name) as its default."
        }
        return "Uses the model configured by \(harnessName)."
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text("\(harnessName) models").font(.headline)
                Text(route.inSandbox ? "Linux Sandbox account" : "This Mac account")
                    .font(.caption).foregroundStyle(.secondary)
                if let signInDescription {
                    Text(signInDescription).font(.caption).foregroundStyle(.secondary)
                }
            }
            TextField("Search by name or model ID", text: $query)
                .textFieldStyle(.roundedBorder)
                .accessibilityLabel("Search models")
            List {
                if query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    modelRow("", title: "Automatic", detail: catalog?.defaultModel?.modelID,
                             description: automaticDescription)
                    if !selection.isEmpty, let catalog, !catalog.models.contains(where: { $0.id == selection }) {
                        modelRow(selection, title: "Current selection", detail: selection, description: "")
                    }
                }
                ForEach(models) { model in
                    modelRow(model.id, title: model.name, detail: model.modelID, description: model.description)
                }
                if let unavailableReason {
                    Text(unavailableReason).foregroundStyle(.secondary)
                } else {
                    switch state {
                    case .loading:
                        ProgressView("Loading models from \(harnessName)…").controlSize(.small)
                    case .failed:
                        Text("Couldn’t load models from \(harnessName). Try Refresh.").foregroundStyle(.secondary)
                    case .unavailable:
                        Text("No model list available. Check that \(harnessName) is installed and signed in.")
                            .foregroundStyle(.secondary)
                    case let .loaded(catalog):
                        if catalog.modelCatalog.models.isEmpty {
                            Text("\(harnessName) reported no selectable models.").foregroundStyle(.secondary)
                        } else if models.isEmpty {
                            Text("No matching models.").foregroundStyle(.secondary)
                        }
                    }
                }
            }
            HStack {
                Button("Enter model ID…") { showsEditor = true }
                Button("Refresh") { refresh += 1 }
                    .disabled(loading || unavailableReason != nil)
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
        }
        .padding(16)
        .frame(width: 480, height: 480)
        .sheet(isPresented: $showsEditor) { AccountModelEditor(selection: $selection) }
        .task(id: LoadKey(route: route, unavailableReason: unavailableReason, refresh: refresh)) {
            state = .unavailable
            guard unavailableReason == nil else { return }
            state = .loading
            do {
                let catalog = try await app.accountModelCatalog(for: route)
                guard !Task.isCancelled else { return }
                state = catalog.map(LoadState.loaded) ?? .unavailable
            } catch {
                if !Task.isCancelled { state = .failed }
            }
        }
    }

    private func modelRow(_ id: String, title: String, detail: String?, description: String) -> some View {
        Button {
            selection = id
            dismiss()
        } label: {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text(title).fontWeight(.medium)
                    if let detail { Text(detail).font(.caption.monospaced()).foregroundStyle(.secondary) }
                    if !description.isEmpty { Text(description).font(.caption).foregroundStyle(.secondary) }
                }
                Spacer()
                if id == selection { Image(systemName: "checkmark").accessibilityLabel("Selected") }
            }
            .padding(.vertical, 4)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

struct AccountModelEditor: View {
    @Environment(\.dismiss) private var dismiss
    @Binding var selection: String
    @State private var draft = ""

    private var modelID: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var isValid: Bool {
        !modelID.isEmpty && !modelID.hasPrefix("-") && !modelID.contains(where: \.isWhitespace)
            && modelID.rangeOfCharacter(from: .controlCharacters) == nil
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Choose a model").font(.headline)
            TextField("Model ID", text: $draft)
                .disableAutocorrection(true)
            Text("Enter a model ID available to your account.")
                .font(.caption).foregroundStyle(.secondary)
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Save") {
                    selection = modelID
                    dismiss()
                }
                .disabled(!isValid)
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 360)
        .onAppear { draft = selection }
    }
}

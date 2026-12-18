import SwiftUI
import AgentSCore

struct AccountModelPicker: View {
    let provider: ModelProvider
    @Binding var selection: String
    @State private var showsEditor = false

    var body: some View {
        LabeledContent("Model") {
            Menu(AccountModelChoices.title(for: selection)) {
                AccountModelChoices(provider: provider, selection: $selection) { showsEditor = true }
            }
        }
        .sheet(isPresented: $showsEditor) { AccountModelEditor(selection: $selection) }
    }
}

struct AccountModelChoices: View {
    let provider: ModelProvider
    @Binding var selection: String
    let edit: () -> Void

    private static let claudeAliases = ["sonnet", "opus", "haiku"]

    static func title(for model: String) -> String {
        if model.isEmpty { return "Automatic" }
        return claudeAliases.contains(model) ? model.capitalized : model
    }

    private var choices: [String] {
        var choices = [""]
        if provider == .claudeAccount { choices += Self.claudeAliases }
        if !choices.contains(selection) { choices.append(selection) }
        return choices
    }

    var body: some View {
        ForEach(choices, id: \.self) { choice in
            Button { selection = choice } label: {
                let title = Self.title(for: choice)
                if choice == selection { Label(title, systemImage: "checkmark") } else { Text(title) }
            }
        }
        Button("Enter model ID…", action: edit)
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

import SwiftUI

struct GitHubContextSection: View {
    @ObservedObject var runtime: GitHubContext
    let showActionItems: () -> Void
    @State private var showConnect = false
    @State private var confirmDisconnect = false
    @State private var token = ""
    @State private var repository = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("GitHub").font(.headline)
            Text("When an agent reads GitHub context, issue and pull request text is sent to its model provider.")
                .font(.callout)
                .foregroundStyle(.secondary)
            if runtime.isConnected {
                Toggle("Sync GitHub action items", isOn: Binding(get: { runtime.syncEnabled }, set: runtime.setSyncEnabled))
                Text("Agent S checks the repositories below for open assignments and direct pull request review requests about every five minutes while it’s running.")
                    .font(.callout).foregroundStyle(.secondary)
                if runtime.syncEnabled {
                    Toggle("Show macOS notifications", isOn: Binding(get: { runtime.notificationsEnabled }, set: { enabled in
                        Task { await runtime.setNotificationsEnabled(enabled) }
                    }))
                    if let error = runtime.notificationError {
                        Text(error).font(.callout).foregroundStyle(.red)
                    }
                    HStack {
                        Button("View Action Items", action: showActionItems)
                        Button("Refresh now", action: runtime.refreshNow)
                            .disabled(runtime.repositories.isEmpty || runtime.isSyncing)
                    }
                    if runtime.isSyncing {
                        ProgressView("Checking GitHub…").controlSize(.small)
                    } else if let date = runtime.lastSync {
                        Text("Last checked \(date.formatted(date: .omitted, time: .shortened))")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    if let error = runtime.syncError {
                        Text(error).font(.callout).foregroundStyle(.red)
                    }
                }
                Divider()
                HStack {
                    Text(runtime.login.map { "Connected as @\($0)" } ?? "Connected")
                        .font(.callout.weight(.medium))
                    Spacer()
                    Button("Disconnect…") { confirmDisconnect = true }
                }
                HStack {
                    TextField("owner/repository", text: $repository).textFieldStyle(.roundedBorder)
                    Button("Add", action: addRepository)
                        .disabled(repository.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
                ForEach(runtime.repositories, id: \.self) { repo in
                    HStack {
                        Link(repo.fullName, destination: repo.url)
                        Spacer()
                        Button { runtime.removeRepository(repo) } label: {
                            Image(systemName: "minus.circle")
                        }
                        .buttonStyle(.borderless)
                        .accessibilityLabel("Remove \(repo.fullName)")
                    }
                }
            } else {
                Button("Connect GitHub…") { showConnect = true }
            }
            if let error = runtime.error {
                Text(error).font(.callout).foregroundStyle(.red)
            }
        }
        .disabled(runtime.isBusy)
        .sheet(isPresented: $showConnect, onDismiss: { token = "" }) {
            VStack(alignment: .leading, spacing: 12) {
                Text("Connect GitHub").font(.headline)
                Link("Create a fine-grained token", destination: URL(string: "https://github.com/settings/personal-access-tokens/new")!)
                Text("Choose the repository owner under Resource owner, then select the repositories you want to add. Your organization may require token approval. Give the token read-only access to Issues and Pull requests. Agent S stores the token in Keychain.")
                    .font(.callout)
                SecureField("Personal access token", text: $token)
                if let error = runtime.error {
                    Text(error).font(.callout).foregroundStyle(.red)
                }
                HStack {
                    Spacer()
                    if runtime.isBusy { ProgressView().controlSize(.small) }
                    Button("Cancel", role: .cancel) { showConnect = false }
                        .keyboardShortcut(.cancelAction)
                    Button("Connect") {
                        let candidate = token
                        token = ""
                        Task {
                            await runtime.connect(candidate)
                            if runtime.isConnected { showConnect = false }
                        }
                    }
                    .keyboardShortcut(.defaultAction)
                    .disabled(token.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            .padding(20)
            .frame(width: 400)
            .disabled(runtime.isBusy)
            .interactiveDismissDisabled(runtime.isBusy)
        }
        .confirmationDialog("Disconnect GitHub?", isPresented: $confirmDisconnect) {
            Button("Disconnect and Remove Repositories", role: .destructive) {
                runtime.disconnect()
                repository = ""
            }
        } message: {
            Text("GitHub sync will stop. Action items that are already saved will stay in your list.")
        }
    }

    private func addRepository() {
        let candidate = repository
        Task {
            if await runtime.addRepository(candidate) { repository = "" }
        }
    }
}

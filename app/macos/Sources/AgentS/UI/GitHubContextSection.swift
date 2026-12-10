import SwiftUI

struct GitHubContextSection: View {
    @ObservedObject var runtime: GitHubContext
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
                Text("Select the repositories you want to add. Give the token read-only access to Issues and Pull requests. Agent S stores the token in Keychain.")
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
            Text("This removes the saved token and repository list from Agent S.")
        }
    }

    private func addRepository() {
        let candidate = repository
        Task {
            if await runtime.addRepository(candidate) { repository = "" }
        }
    }
}

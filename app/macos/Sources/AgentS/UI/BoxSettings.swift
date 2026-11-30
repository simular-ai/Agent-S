import AgentSCore
import SwiftUI

/// The Simular Box connection and the Box this agent works on.
struct BoxSettings: View {
    @EnvironmentObject private var model: AppModel
    var showKey = false

    var body: some View {
        Section("Simular Box") {
            if let endpoint = model.agent.config.endpoint {
                EndpointKeySettings(endpoint: endpoint, hasKey: model.hasSelectedBoxKey).id(endpoint)
            } else if showKey || !model.hasBoxKey {
                BoxConnectionSettings()
            }
            TextField("Box", text: $model.boxName, prompt: Text("Default Simular Box"))
            Text("The harness uses only your Box’s browser, shell, and files.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct BoxConnectionSettings: View {
    @EnvironmentObject private var model: AppModel
    @State private var showsSignIn = false

    var body: some View {
        if model.hasBoxAccount {
            LabeledContent("Simular Box") {
                HStack {
                    Label("Signed in", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
                    Button("Disconnect") { Task { await model.disconnectBoxAccount() } }
                }
            }
            if let error = model.boxSignInError {
                Text(error).font(.caption).foregroundStyle(.red)
            }
        } else {
            Button(model.boxNeedsReconnect ? "Reconnect Simular Box" : "Sign in to Simular Box") {
                showsSignIn = true
            }
            .sheet(isPresented: $showsSignIn) { BoxSignInSheet() }
        }
        if BoxAccount.hasLegacyKey {
            KeySetup.box(model)
        }
    }
}

struct BoxSignInSheet: View {
    @EnvironmentObject private var model: AppModel
    @Environment(\.dismiss) private var dismiss
    var claimsComputer = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Sign in to Simular Box").font(.headline)
            Text(claimsComputer
                 ? "Your Box is a private cloud computer you own. Sign in at box.simular.ai to claim it."
                 : "Sign in at box.simular.ai to connect a private cloud computer for your agents.")
                .foregroundStyle(.secondary)
            BoxSignInActions(claimsComputer: claimsComputer)
            Button("Close") { dismiss() }
                .keyboardShortcut(.cancelAction)
                .frame(maxWidth: .infinity, alignment: .trailing)
        }
        .padding(20)
        .frame(width: 410)
        .onChange(of: model.hasBoxAccount) { _, connected in if connected { dismiss() } }
        .onChange(of: model.hasBoxKey) { _, connected in if connected { dismiss() } }
        .onDisappear { if !model.hasBoxAccount { model.cancelBoxSignIn() } }
    }
}

struct BoxSignInActions: View {
    @EnvironmentObject private var model: AppModel
    var claimsComputer = false

    var body: some View {
        if model.isSigningIntoBox {
            HStack {
                ProgressView().controlSize(.small)
                Text("Continue in your browser")
                Button("Cancel") { model.cancelBoxSignIn() }
            }
        } else {
            Button(title) { model.signIntoBox() }
                .buttonStyle(.borderedProminent)
            if let error = model.boxSignInError {
                Text(error).font(.caption).foregroundStyle(.red)
            }
            Link("Open box.simular.ai", destination: Box.portal).font(.callout)
            DisclosureGroup("Paste a key instead") { KeySetup.box(model) }
        }
    }

    private var title: String {
        if model.boxNeedsReconnect { return "Reconnect Simular Box" }
        return claimsComputer ? "Sign in to claim your cloud computer" : "Sign in to Simular Box"
    }
}

struct BoxAgentSetupRow: View {
    @EnvironmentObject private var model: AppModel
    let selected: Bool

    var body: some View {
        Button { model.selectBoxAgentSetup() } label: {
            HStack(spacing: 12) {
                AgentAvatar(name: "Box Agent", avatarImage: nil, avatarColor: nil, size: 36)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Box Agent").font(.body.weight(.medium)).lineLimit(1)
                    Text(model.hasBoxKey ? "Connect a harness and model" : "Claim your cloud computer")
                        .font(.callout).foregroundStyle(.secondary).lineLimit(1)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.horizontal, 10).padding(.vertical, 8)
            .background(selected ? Theme.bubble.opacity(1.6) : Color.clear, in: RoundedRectangle(cornerRadius: 12))
            .contentShape(RoundedRectangle(cornerRadius: 12))
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

struct BoxAgentSetupView: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                WindowHeaderSpace()
                Text("Box Agent").font(.headline)
                WindowHeaderSpace()
            }
            .frame(height: Theme.titleBarHeight)

            if model.hasBoxKey {
                NewAgentSheet(.boxAgent)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        CloudHandoffLogo(computer: .box)
                        Text("Your private cloud computer").font(.title3.weight(.semibold))
                        Text("Your Box is privately owned by you. Sign in to claim it, then connect a harness and model to start chatting with Box Agent.")
                            .foregroundStyle(.secondary)
                        CloudTrialCreditsNote("5,000 free Box credits, valid for 90 days")
                        BoxSignInActions(claimsComputer: true)
                    }
                    .frame(maxWidth: 460, alignment: .leading)
                    .padding(24)
                    .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 14))
                    .padding(.horizontal, 24)
                    .padding(.top, 32)
                }
            }
        }
        .task(id: model.boxKeyRevision(for: nil)) { await model.watchBoxComputer() }
    }
}

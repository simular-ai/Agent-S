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
            .sheet(isPresented: $showsSignIn) { BoxSignInSheet(claim: false) }
        }
        if BoxAccount.hasLegacyKey {
            KeySetup.box(model)
        }
    }
}

struct BoxSignInSheet: View {
    @EnvironmentObject private var model: AppModel
    @Environment(\.dismiss) private var dismiss
    let claim: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(claim ? "Claim your free Box computer" : "Sign in to Simular Box")
                .font(.headline)
            Text("Sign in at box.simular.ai to connect a private cloud computer for your agents.")
                .foregroundStyle(.secondary)
            if model.isSigningIntoBox {
                HStack {
                    ProgressView().controlSize(.small)
                    Text("Continue in your browser")
                }
            } else {
                Button("Sign in to Simular Box") { model.signIntoBox(claim: claim) }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
                if let error = model.boxSignInError {
                    Text(error).font(.caption).foregroundStyle(.red)
                }
                Link("Open box.simular.ai", destination: Box.portal).font(.callout)
                DisclosureGroup("Paste a key instead") { KeySetup.box(model) }
            }
            HStack {
                Spacer()
                Button("Cancel") {
                    model.cancelBoxSignIn()
                    dismiss()
                }
                .keyboardShortcut(.cancelAction)
            }
        }
        .padding(20)
        .frame(width: 410)
        .onChange(of: model.hasBoxAccount) { _, connected in if connected { dismiss() } }
        .onChange(of: model.hasBoxKey) { _, connected in
            if connected {
                if claim { model.continueBoxSetup() }
                dismiss()
            }
        }
        .onDisappear { if !model.hasBoxAccount { model.cancelBoxSignIn() } }
    }
}

struct BoxSidebarSection: View {
    @EnvironmentObject private var model: AppModel
    let openSettings: () -> Void
    @AppStorage("BoxOfferDismissed") private var dismissed = false
    @State private var showsSignIn = false
    @State private var installed: [Harness] = []
    @State private var setupError: String?

    var body: some View {
        Group {
            if model.hasBoxKey {
                VStack(alignment: .leading, spacing: 5) {
                    if let computer = model.boxComputer {
                        Link(destination: computer.url ?? Box.portal) {
                            HStack {
                                Image(systemName: "desktopcomputer")
                                Text(computer.name).lineLimit(1)
                                Spacer(minLength: 6)
                                if let status = computer.status {
                                    Text(status).font(.caption).foregroundStyle(.secondary)
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        if let credits = computer.creditsRemaining {
                            Text("\(credits.formatted()) credits left").font(.caption).foregroundStyle(.secondary)
                        }
                        if model.boxSetupPending {
                            if installed.isEmpty {
                                Link("Install Claude Code", destination: URL(string: "https://code.claude.com/docs/en/setup")!)
                            } else if installed.count == 1, let harness = installed.first {
                                if harness == .deepSeek, !model.hasOpenRouterKey {
                                    Button("Connect OpenRouter", action: openSettings)
                                } else {
                                    Button("Open Box chat") { openAgent(harness) }
                                }
                            } else {
                                Menu("Open Box chat") {
                                    ForEach(installed, id: \.self) { harness in
                                        Button(harness.displayName) { openAgent(harness) }
                                    }
                                }
                            }
                        }
                    } else if model.boxStatusChecked {
                        Link("Open Simular Box", destination: Box.portal)
                    } else {
                        Label("Checking Simular Box…", systemImage: "desktopcomputer").foregroundStyle(.secondary)
                    }
                    if let setupError {
                        Text(setupError).font(.caption).foregroundStyle(.secondary)
                    }
                }
                .font(.callout)
                .padding(.horizontal, 8).padding(.vertical, 4)
            }
            if model.boxNeedsReconnect || (!model.hasBoxKey && !dismissed) {
                VStack(alignment: .leading, spacing: 7) {
                    HStack(alignment: .top) {
                        Label(model.boxNeedsReconnect ? "Reconnect Simular Box" : "Your free Box computer",
                              systemImage: model.boxNeedsReconnect ? "desktopcomputer" : "gift")
                            .font(.callout.weight(.semibold))
                        Spacer(minLength: 4)
                        Button {
                            if model.boxNeedsReconnect { model.dismissBoxReconnect() }
                            else { dismissed = true }
                        } label: {
                            Image(systemName: "xmark").font(.caption)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Dismiss Box offer")
                    }
                    if !model.boxNeedsReconnect {
                        Text("A private cloud computer for your agents. Claim 5,000 credits valid for 90 days on a 4 vCPU, 8 GB Box.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Button(model.boxNeedsReconnect ? "Reconnect" : "Claim") { showsSignIn = true }
                        .controlSize(.small)
                }
                .padding(10)
                .background(Color.indigo.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
                .fixedSize(horizontal: false, vertical: true)
            }
        }
        .sheet(isPresented: $showsSignIn) { BoxSignInSheet(claim: !model.boxNeedsReconnect) }
        .task(id: model.boxKeyRevision(for: nil)) { await model.watchBoxComputer() }
        .onAppear { installed = BoxAccount.installedHarnesses }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            installed = BoxAccount.installedHarnesses
        }
        .onChange(of: model.boxComputer) { _, computer in
            if computer != nil { openSingleHarnessIfReady() }
        }
        .onChange(of: model.hasOpenRouterKey) { _, connected in
            if connected { openSingleHarnessIfReady() }
        }
    }

    private func openSingleHarnessIfReady() {
        guard model.boxComputer != nil, model.boxSetupPending, installed.count == 1, let harness = installed.first,
              harness != .deepSeek || model.hasOpenRouterKey else { return }
        openAgent(harness)
    }

    private func openAgent(_ harness: Harness) {
        if harness == .deepSeek, !model.hasOpenRouterKey {
            openSettings()
            return
        }
        do {
            try model.openBoxAgent(using: harness)
            setupError = nil
        } catch {
            setupError = error.localizedDescription
        }
    }
}

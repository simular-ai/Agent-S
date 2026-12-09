import AgentSCore
import SwiftUI

struct SlackContextPanel: View {
    @ObservedObject var runtime: SlackRuntime
    @ObservedObject var actionItems: ActionItems
    let ask: (ActionItem) -> Void
    let showActionItems: () -> Void
    @State private var messages: [SlackMessage] = []
    @State private var channelQuery = ""
    @State private var showConnect = false
    @State private var confirmDisconnect = false
    @State private var token = ""

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("Slack").font(.headline)
                Text("When an agent reads Slack context, the synced text is sent to its model provider.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                if let identity = runtime.identity {
                    HStack {
                        Text("\(identity.team) · \(identity.user)")
                            .font(.callout.weight(.medium))
                        Spacer()
                        Button("Disconnect…") { confirmDisconnect = true }
                            .disabled(runtime.isBusy)
                    }
                    channelList
                    transcript
                } else {
                    HStack {
                        if runtime.hasToken {
                            Button("Retry") { Task { await runtime.retry() } }
                                .disabled(runtime.isBusy)
                            Button("Disconnect…") { confirmDisconnect = true }
                                .disabled(runtime.isBusy)
                        } else {
                            Button("Connect Slack…") { showConnect = true }
                        }
                        if runtime.isBusy { ProgressView().controlSize(.small) }
                    }
                }
                if let error = runtime.error {
                    Text(error).font(.callout).foregroundStyle(.red)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(16)
        }
        .task(id: runtime.summary) { messages = await runtime.recentMessages() }
        .onChange(of: runtime.followed) {
            messages.removeAll { !runtime.followed.contains($0.channel) }
        }
        .sheet(isPresented: $showConnect, onDismiss: { token = "" }) {
            VStack(alignment: .leading, spacing: 12) {
                Text("Connect Slack").font(.headline)
                Text("Paste a Slack user token for an app installed in your workspace. Agent S saves it in Keychain.")
                Text(SlackAPI.userScopes.joined(separator: ", "))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                SecureField("Slack user token", text: $token)
                if let error = runtime.error {
                    Text(error).font(.callout).foregroundStyle(.red)
                }
                HStack {
                    Spacer()
                    Button("Cancel", role: .cancel) { showConnect = false }
                        .keyboardShortcut(.cancelAction)
                    Button("Connect") {
                        let candidate = token
                        token = ""
                        Task {
                            await runtime.connect(candidate)
                            if runtime.identity != nil { showConnect = false }
                        }
                    }
                    .keyboardShortcut(.defaultAction)
                    .disabled(token.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            .padding(20)
            .frame(width: 410)
            .disabled(runtime.isBusy)
            .interactiveDismissDisabled(runtime.isBusy)
        }
        .confirmationDialog("Disconnect Slack?", isPresented: $confirmDisconnect) {
            Button("Disconnect and Remove Local Context", role: .destructive) {
                Task { await runtime.disconnect() }
            }
        } message: {
            Text("This stops syncing and removes the saved token, followed channels, and local Slack transcript.")
        }
    }

    private var channelList: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Follow channels").font(.subheadline.weight(.semibold))
                Spacer()
                Button {
                    Task { await runtime.refreshChannels() }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .accessibilityLabel("Refresh Slack channels")
                .help("Refresh Slack channels")
            }
            TextField("Search channels", text: $channelQuery)
                .textFieldStyle(.roundedBorder)
            let query = channelQuery.trimmingCharacters(in: .whitespacesAndNewlines).trimmingPrefix("#")
            let matches = runtime.channels.filter { query.isEmpty || $0.name.localizedStandardContains(query) }
            if matches.isEmpty {
                Text("No channels found.").foregroundStyle(.secondary)
            }
            ForEach(matches) { channel in
                Toggle(isOn: Binding(get: { runtime.followed.contains(channel.id) }, set: { enabled in
                    Task { await runtime.setFollowed(channel, to: enabled) }
                })) {
                    Label(channel.label, systemImage: channel.isPrivate ? "lock" : "number")
                }
                .toggleStyle(.checkbox)
            }
        }
        .disabled(runtime.isBusy)
    }

    @ViewBuilder
    private func messageActions(_ item: ActionItem) -> some View {
        Button("Ask about this") { ask(item) }.fixedSize()
        Button(actionItems.contains(item) ? "View Action Items" : "Add to Action Items") {
            if actionItems.add(item) { showActionItems() }
        }
        .fixedSize()
    }

    @ViewBuilder
    private var transcript: some View {
        if let summary = runtime.summary, summary.channels > 0 {
            Divider()
            Text("Synced context").font(.subheadline.weight(.semibold))
            if let tick = runtime.lastTick {
                if tick.needsReconnect {
                    Text("Slack access expired or a scope is missing. Disconnect and connect with a working token.")
                        .foregroundStyle(.red)
                } else {
                    Text("Last checked \(tick.at.formatted(date: .omitted, time: .shortened))")
                        .foregroundStyle(.secondary)
                    ForEach(tick.errors.keys.sorted(), id: \.self) { id in
                        if runtime.followed.contains(id), let code = tick.errors[id] {
                            Text("\(runtime.channels.first { $0.id == id }?.label ?? id) · \(code)")
                                .foregroundStyle(.red)
                        }
                    }
                }
            }
            if messages.isEmpty {
                Text("No messages synced yet.").font(.callout).foregroundStyle(.secondary)
            }
            ForEach(Array(messages.enumerated()), id: \.offset) { _, message in
                if let item = runtime.actionItem(for: message), let source = item.sources.first {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(verbatim: source.author).font(.callout.weight(.semibold))
                        if let channel = runtime.channels.first(where: { $0.id == message.channel }) {
                            Text(channel.label + " · " + Date(timeIntervalSince1970: SlackMessage.time(message.ts))
                                .formatted(date: .abbreviated, time: .shortened))
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        ActionItemQuote(text: source.quote)
                        Link("Open in Slack", destination: source.url).font(.caption)
                        ViewThatFits(in: .horizontal) {
                            HStack { messageActions(item) }
                            VStack(alignment: .leading) { messageActions(item) }
                        }
                        .controlSize(.small)
                    }
                    .modifier(ActionItemCardStyle())
                }
            }
            if let error = actionItems.error {
                Text(error).font(.caption).foregroundStyle(.red)
            }
        } else {
            Text("Choose channels to sync about once a minute while Agent S is open.")
                .foregroundStyle(.secondary)
        }
    }
}

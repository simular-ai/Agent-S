import AgentSCore
import SwiftUI

struct SlackContextPanel: View {
    @ObservedObject var runtime: SlackRuntime
    let github: GitHubContext
    @ObservedObject var actionItems: ActionItems
    let ask: (ActionItem) -> Void
    let requestDraft: (String) -> Bool
    let showActionItems: () -> Void
    @State private var messages: [SlackMessage] = []
    @State private var showConnect = false
    @State private var confirmDisconnect = false
    @State private var token = ""
    @State private var channelSearch = ""
    @State private var draftError = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                GitHubContextSection(runtime: github)
                Divider()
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
                Link("Open Slack app settings ↗", destination: URL(string: "https://api.slack.com/apps")!)
                VStack(alignment: .leading, spacing: 6) {
                    Text("1. Open or create a Slack app. Go to **OAuth & Permissions → User Token Scopes** and add the scopes below.")
                    Text(SlackAPI.userScopes.joined(separator: ", "))
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                    Text("2. Install or reinstall the app in your workspace to grant those permissions.")
                    Text("3. Copy the **User OAuth Token** (starts with `xoxp-`) from **OAuth & Permissions** and paste it below. Agent S saves it in Keychain.")
                }
                .font(.callout)
                SecureField("User OAuth Token (xoxp-…)", text: $token)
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
        let query = channelSearch.trimmingCharacters(in: .whitespacesAndNewlines).trimmingPrefix("#")
        let visibleChannels = runtime.channels.filter { query.isEmpty || $0.name.localizedStandardContains(query) }

        return VStack(alignment: .leading, spacing: 8) {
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
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass")
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
                TextField("Search channels", text: $channelSearch)
                    .textFieldStyle(.roundedBorder)
                if !channelSearch.isEmpty {
                    Button {
                        channelSearch = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel("Clear channel search")
                    .help("Clear channel search")
                }
            }
            if runtime.channels.isEmpty {
                Text("No channels found.").foregroundStyle(.secondary)
            } else if visibleChannels.isEmpty {
                Text("No channels match your search.").foregroundStyle(.secondary)
            }
            ForEach(visibleChannels) { channel in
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
    private func messageActions(_ item: ActionItem, message: SlackMessage) -> some View {
        if let identity = runtime.identity,
           let channel = runtime.channels.first(where: { $0.id == message.channel }),
           let prompt = ChatSlackReplyDraft.request(for: message, in: channel, as: identity) {
            Button("Draft reply") { draftError = !requestDraft(prompt) }.fixedSize()
        }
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
                            HStack { messageActions(item, message: message) }
                            VStack(alignment: .leading) { messageActions(item, message: message) }
                        }
                        .controlSize(.small)
                    }
                    .modifier(ActionItemCardStyle())
                }
            }
            if draftError {
                Text("Couldn’t request a draft. Check the selected chat and try again.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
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

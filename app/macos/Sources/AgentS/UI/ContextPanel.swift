import AgentSCore
import SwiftUI

enum SlackPanelLayout {
    /// The channel list scrolls inside this box instead of stretching the whole panel.
    static let channelListMaxHeight: CGFloat = 240
}

struct ContextPanel: View {
    enum Section: String, CaseIterable {
        case gmail = "Gmail"
        case github = "GitHub"
        case settings = "Settings"
    }

    @ObservedObject var runtime: SlackRuntime
    let github: GitHubContext
    @ObservedObject var gmail: GmailContext
    @ObservedObject var actionItems: ActionItems
    let showGitHubActionItems: () -> Void
    @State private var section: Section = .gmail

    var body: some View {
        VStack(spacing: 0) {
            Picker("Context view", selection: $section) {
                ForEach(Section.allCases, id: \.self) { part in
                    Text(part.rawValue).tag(part)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .accessibilityLabel("Context view")
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    switch section {
                    case .gmail: gmailFeed
                    case .github: GitHubContextSection(runtime: github, showActionItems: showGitHubActionItems)
                    case .settings: settings
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(16)
            }
            .id(section)
        }
    }

    @ViewBuilder
    private var settings: some View {
        SlackConnectionSettings(runtime: runtime)
        Divider()
        GmailContextSettings(runtime: gmail)
    }

    @ViewBuilder
    private var gmailFeed: some View {
        if gmail.account == nil {
            Text("Connect Gmail to see recent unread and starred inbox messages.").foregroundStyle(.secondary)
            Button("Open Context Settings") { section = .settings }
        } else {
            HStack {
                Button("Sync now") { Task { await gmail.sync() } }.disabled(gmail.isBusy)
                if gmail.isBusy { ProgressView().controlSize(.small) }
                Spacer()
                if let date = gmail.lastSync {
                    Text("Synced \(date.formatted(date: .omitted, time: .shortened))")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            if let error = gmail.error {
                Text(error).font(.callout).foregroundStyle(.red)
            }
            if gmail.entries.isEmpty, gmail.lastSync != nil {
                Text("No recent unread or starred inbox messages.").foregroundStyle(.secondary)
            }
            ActionItemAgeTimeline(items: gmail.entries.map(\.item)) { now in
                ForEach(ActionItem.ranked(gmail.entries, item: { $0.item }, at: now), id: \.value.id) { entry in
                    let item = entry.value.item
                    ActionItemSummary(item: item, names: [:], priority: entry.priority, now: now) {
                        let saved = actionItems.contains(item)
                        Button(saved ? "Added to Action Items" : "Add to Action Items") { actionItems.add(item) }
                            .disabled(saved).controlSize(.small)
                    }
                }
            }
            if let error = actionItems.error {
                Text(error).font(.caption).foregroundStyle(.red)
            }
        }
    }

}

/// A Slack profile photo with an initials fallback.
struct SlackAuthorBadge: View {
    let name: String
    let photo: URL?

    private var initials: String {
        let letters = name.split(separator: " ").prefix(2).compactMap(\.first)
        return letters.isEmpty ? "?" : String(letters).uppercased()
    }

    var body: some View {
        Circle()
            .fill(Theme.bubble)
            .overlay { Circle().strokeBorder(Theme.hairline) }
            .overlay { Text(verbatim: initials).font(.caption2.weight(.semibold)).foregroundStyle(.secondary) }
            .overlay {
                if let photo {
                    AsyncImage(url: photo) { phase in
                        if let image = phase.image {
                            image.resizable().scaledToFill()
                        }
                    }
                    .clipShape(Circle())
                }
            }
            .frame(width: 22, height: 22)
            .accessibilityHidden(true)
    }
}

struct SlackConnectionSettings: View {
    @ObservedObject var runtime: SlackRuntime
    @State private var showConnect = false
    @State private var confirmDisconnect = false
    @State private var token = ""
    @State private var channelSearch = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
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
                if runtime.lastTick?.needsReconnect == true {
                    Text("Slack access expired or a scope is missing. Disconnect and connect with a working token.")
                        .font(.callout)
                        .foregroundStyle(.red)
                }
                channelList
                Text("Slack sync runs while Agent S is open. How quickly channels update depends on Slack’s rate limit.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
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
        let visibleFollowedCount = visibleChannels.count { runtime.followed.contains($0.id) }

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
            // The search field stays above the list so filtering never scrolls out of reach.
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
            HStack {
                Button("Select all") {
                    Task { await runtime.setFollowed(visibleChannels, to: true) }
                }
                .disabled(visibleFollowedCount == visibleChannels.count)
                .help("Follow all channels in this list")
                Button("Deselect all") {
                    Task { await runtime.setFollowed(visibleChannels, to: false) }
                }
                .disabled(visibleFollowedCount == 0)
                .help("Unfollow all channels in this list and remove their synced messages")
                Spacer()
                Text("\(visibleFollowedCount) of \(visibleChannels.count) followed")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .controlSize(.small)
            VStack(alignment: .leading, spacing: 4) {
                if runtime.channels.isEmpty {
                    Text("No channels found.").foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else if visibleChannels.isEmpty {
                    Text("No channels match your search.").foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 4) {
                            ForEach(visibleChannels) { channel in
                                Toggle(isOn: Binding(get: { runtime.followed.contains(channel.id) },
                                                     set: { enabled in
                                                         Task { await runtime.setFollowed([channel], to: enabled) }
                                                     })) {
                                    Label(channel.label, systemImage: channel.isPrivate ? "lock" : "number")
                                        .lineLimit(1)
                                }
                                .toggleStyle(.checkbox)
                            }
                        }
                        .padding(.trailing, 8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxHeight: SlackPanelLayout.channelListMaxHeight)
                    .scrollIndicators(.automatic)
                }
            }
            .padding(9)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 8))
            .overlay {
                RoundedRectangle(cornerRadius: 8).strokeBorder(Theme.hairline).allowsHitTesting(false)
            }
        }
        .disabled(runtime.isBusy)
    }
}

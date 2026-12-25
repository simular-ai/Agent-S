import AgentSCore
import SwiftUI

enum SlackPanelLayout {
    /// The channel list scrolls inside this box instead of stretching the whole panel.
    static let channelListMaxHeight: CGFloat = 240
}

struct ContextPanel: View {
    private enum Section: String, CaseIterable {
        case feed = "Feed"
        case gmail = "Gmail"
        case github = "GitHub"
        case settings = "Settings"
    }

    private enum SlackFeedFilter: String, CaseIterable {
        case latest = "Latest"
        case requests = "Requests"
    }

    @ObservedObject var runtime: SlackRuntime
    let github: GitHubContext
    @ObservedObject var gmail: GmailContext
    @ObservedObject var actionItems: ActionItems
    let ask: (ActionItem) -> Void
    let requestDraft: (String) -> Bool
    let showActionItems: () -> Void
    let showGitHubActionItems: () -> Void
    @State private var draftError = false
    @State private var preparingDrafts = Set<String>()
    /// Which cards a long message has been opened in, keyed by channel and timestamp.
    @State private var expanded = Set<String>()
    @State private var section: Section = .feed
    @State private var slackFeedFilter: SlackFeedFilter = .latest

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
                    case .feed: feed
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
    private var feed: some View {
        if runtime.identity == nil {
            if runtime.isBusy {
                ProgressView("Connecting to Slack…").controlSize(.small)
            } else {
                Text(runtime.hasToken ? "Slack connection needs attention."
                                     : "Connect Slack and follow channels to see messages here.")
                    .foregroundStyle(.secondary)
                Button("Open Context Settings") { section = .settings }
            }
        } else if runtime.lastTick?.needsReconnect == true {
            Text("Slack needs to reconnect before it can sync messages.").foregroundStyle(.secondary)
            Button("Open Context Settings") { section = .settings }
        } else if runtime.summary == nil {
            ProgressView("Loading Slack context…").controlSize(.small)
        } else if runtime.followed.isEmpty {
            Text("Follow Slack channels to see their messages here.").foregroundStyle(.secondary)
            Button("Choose channels") { section = .settings }
        } else {
            transcript
        }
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

    private func expandedBinding(_ key: String) -> Binding<Bool> {
        Binding(get: { expanded.contains(key) }, set: { isOpen in
            if isOpen { expanded.insert(key) } else { expanded.remove(key) }
        })
    }

    @ViewBuilder
    private func messageActions(_ item: ActionItem, message: SlackMessage) -> some View {
        if runtime.identity != nil {
            let preparing = preparingDrafts.contains(message.id)
            let title = runtime.repliedMessageIDs.contains(message.id) ? "Draft another reply" : "Draft reply"
            Button(preparing ? "Checking thread…" : title) {
                guard preparingDrafts.insert(message.id).inserted else { return }
                Task {
                    defer { preparingDrafts.remove(message.id) }
                    guard let prompt = await runtime.requestDraft(for: message) else {
                        draftError = true
                        return
                    }
                    draftError = !requestDraft(prompt)
                }
            }
            .disabled(preparing)
            .fixedSize()
        }
        Button("Ask about this") { ask(item) }.fixedSize()
        Button(actionItems.contains(item) ? "View Action Items" : "Add to Action Items") {
            if actionItems.add(item) { showActionItems() }
        }
        .fixedSize()
    }

    @ViewBuilder
    private var transcript: some View {
        if let tick = runtime.lastTick {
            Text("Last checked \(tick.at.formatted(date: .omitted, time: .shortened))")
                .font(.caption)
                .foregroundStyle(.secondary)
            if runtime.namesUnavailable {
                Text("This Slack token can’t read the workspace’s people, so cards may show user IDs. Add users:read under User Token Scopes, reinstall the Slack app, then reconnect with the updated token to show names and photos.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            if tick.errors.values.contains("ratelimited") {
                Text("Slack is limiting sync requests. Updates will resume automatically.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            let failedChannels = tick.errors.keys.filter {
                runtime.followed.contains($0) && tick.errors[$0] != "ratelimited"
            }.sorted()
            if !failedChannels.isEmpty {
                DisclosureGroup("Slack sync issues") {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(failedChannels, id: \.self) { id in
                            if let code = tick.errors[id] {
                                Text("\(runtime.channels.first { $0.id == id }?.label ?? id) · \(code)")
                            }
                        }
                    }
                }
                .font(.caption)
            }
        }
        Picker("Slack messages", selection: $slackFeedFilter) {
            ForEach(SlackFeedFilter.allCases, id: \.self) { filter in
                Text(filter.rawValue).tag(filter)
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .accessibilityLabel("Slack messages")
        let showsRequests = slackFeedFilter == .requests
        let dismissed = showsRequests
            ? runtime.identity.map { actionItems.dismissedSlackPaths(as: $0) } ?? []
            : []
        let messages = showsRequests ? runtime.pendingMessages : runtime.recentMessages
        let cards = messages.compactMap { message -> (message: SlackMessage, item: ActionItem)? in
            guard runtime.followed.contains(message.channel),
                  let item = runtime.actionItem(for: message), let source = item.sources.first,
                  !dismissed.contains(source.url.path) else { return nil }
            return (message, item)
        }
        if cards.isEmpty {
            Text(runtime.lastTick == nil ? "Checking Slack…"
                 : showsRequests ? "No unaddressed requests." : "No Slack messages synced yet.")
                .font(.callout).foregroundStyle(.secondary)
        }
        ActionItemAgeTimeline(items: cards.map(\.item)) { now in
            let entries = showsRequests
                ? ActionItem.ranked(cards, item: { $0.item }, at: now)
                    .map { (value: $0.value, priority: Optional($0.priority)) }
                : cards.map { (value: $0, priority: nil) }
            ForEach(entries.prefix(40), id: \.value.message.id) { entry in
                let (message, item) = entry.value
                if let source = item.sources.first {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 6) {
                            let author = SlackMarkup.authorName(source.author, names: runtime.names)
                            SlackAuthorBadge(name: author, photo: message.user.flatMap { runtime.avatars[$0] })
                            Text(verbatim: author)
                                .font(.callout.weight(.semibold))
                            if runtime.repliedMessageIDs.contains(message.id) {
                                Label("Replied", systemImage: "checkmark.circle")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.secondary)
                            }
                            if let priority = entry.priority {
                                ActionItemPriorityBadge(priority: priority)
                            }
                        }
                        if let channel = runtime.channels.first(where: { $0.id == message.channel }),
                           let workspace = runtime.identity?.teamID {
                            SlackChannelLink(channel: channel, workspace: workspace)
                        }
                        if let date = source.slackMessageDate {
                            ContextMessageTimestamp(date: date, now: now)
                        }
                        SlackMessageBody(text: source.quote, names: runtime.names,
                                         expanded: expandedBinding(message.id))
                        if let identity = runtime.identity {
                            SlackThreadContextView(runtime: runtime, message: message, identity: identity)
                        }
                        Link(message.isReply ? "Open reply in Slack" : "Open message in Slack",
                             destination: source.url).font(.caption)
                        ViewThatFits(in: .horizontal) {
                            HStack { messageActions(item, message: message) }
                            VStack(alignment: .leading) { messageActions(item, message: message) }
                        }
                        .controlSize(.small)
                    }
                    .modifier(ActionItemCardStyle())
                }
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
    }
}

/// A Slack message as the person wrote it: clickable links, real names for mentions, and a long
/// message folded to six lines until it is asked for.
private struct SlackMessageBody: View {
    let text: String
    let names: [String: String]
    @Binding var expanded: Bool

    private var isLong: Bool {
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false).count
        return lines > 6 || text.count > 420
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(SlackMarkup.attributed(text, names: names))
                .font(.callout)
                .textSelection(.enabled)
                .lineLimit(expanded ? nil : 6)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityLabel("Message text")
                .accessibilityValue(Text(verbatim: SlackMarkup.plain(text, names: names)))
            if isLong {
                Button(expanded ? "Show less" : "Show more") { expanded.toggle() }
                    .buttonStyle(.link)
                    .font(.caption)
                    .accessibilityHint("Shows the rest of the message")
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 6))
        .overlay(alignment: .leading) {
            RoundedRectangle(cornerRadius: 1).fill(.secondary.opacity(0.5)).frame(width: 2)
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

import AgentSCore
import AppKit
import SwiftUI

struct SlackChannelLink: View {
    let channel: SlackChannel
    let workspace: String

    var body: some View {
        if let destination {
            Link(destination: destination) {
                Label(channel.label, systemImage: "arrow.up.right")
                    .labelStyle(.titleAndIcon)
                    .font(.callout.weight(.semibold))
            }
            .help("Open \(channel.label) in Slack")
        } else {
            Text(verbatim: channel.label).font(.callout.weight(.semibold))
        }
    }

    private var destination: URL? {
        var link = URLComponents()
        link.scheme = "slack"
        link.host = "channel"
        link.queryItems = [URLQueryItem(name: "team", value: workspace), URLQueryItem(name: "id", value: channel.id)]
        if let native = link.url, NSWorkspace.shared.urlForApplication(toOpen: native) != nil {
            return native
        }
        link.scheme = "https"
        link.host = "app.slack.com"
        link.path = "/client/\(workspace)/\(channel.id)"
        link.query = nil
        return link.url
    }
}

struct SlackThreadContextView: View {
    @ObservedObject var runtime: SlackRuntime
    let message: SlackMessage
    let identity: SlackIdentity

    @State private var expanded = false
    @State private var context: SlackInbox.MessageContext?
    @State private var loading = false
    @State private var refreshError: String?

    private struct CacheUpdate: Equatable {
        let tick: SlackSync.Tick?
        let summary: SlackInbox.Summary?
    }

    var body: some View {
        if let workspace = identity.teamID {
            DisclosureGroup(message.isReply ? "Thread reply · View context" : "Thread context", isExpanded: $expanded) {
                if expanded {
                    VStack(alignment: .leading, spacing: 8) {
                        if let context {
                            if !context.thread.isEmpty {
                                ForEach(context.thread) { row($0) }
                            }
                            if !context.nearby.isEmpty {
                                Text("Nearby channel posts").font(.caption.weight(.semibold))
                                ForEach(context.nearby) { row($0) }
                            }
                        }
                        if loading {
                            ProgressView("Checking Slack for replies…").controlSize(.small)
                        } else if let refreshError {
                            Text(refreshError).foregroundStyle(.secondary)
                        } else if context?.thread.allSatisfy({ $0.id == message.id }) ?? true {
                            Text("No other messages in this thread.").foregroundStyle(.secondary)
                        }
                    }
                    .padding(.top, 6)
                    .task { await refresh(workspace: workspace) }
                    .task(id: CacheUpdate(tick: runtime.lastTick, summary: runtime.summary)) {
                        await loadCache(workspace: workspace)
                    }
                }
            }
            .font(.caption)
        }
    }

    private func loadCache(workspace: String) async {
        let cached = try? await runtime.threadContext(for: message, workspace: workspace, account: identity.userID)
        if !Task.isCancelled, let cached { context = cached }
    }

    private func refresh(workspace: String) async {
        loading = true
        refreshError = nil
        defer { loading = false }
        do {
            let refreshed = try await runtime.threadContext(for: message, workspace: workspace,
                                                             account: identity.userID, refresh: true)
            if !Task.isCancelled, let refreshed { context = refreshed }
        } catch {
            guard !Task.isCancelled else { return }
            refreshError = (error as? SlackAPIError)?.code == "ratelimited"
                ? "Slack is limiting requests. Showing synced messages."
                : "Couldn’t refresh this thread. Open the message in Slack for the latest replies."
        }
    }

    private func row(_ entry: SlackMessage) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Text(verbatim: runtime.displayName(for: entry)).fontWeight(.semibold)
                if SlackMessage.time(entry.ts) > 0 {
                    Text(Date(timeIntervalSince1970: SlackMessage.time(entry.ts)),
                         format: .dateTime.month(.abbreviated).day().hour().minute())
                        .foregroundStyle(.secondary)
                }
                if entry.id == message.id {
                    Text("Selected").foregroundStyle(.secondary)
                }
            }
            Text(SlackMarkup.attributed(entry.text, names: runtime.names))
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(6)
        .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 5))
    }
}

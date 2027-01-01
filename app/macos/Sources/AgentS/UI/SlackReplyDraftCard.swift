import AgentSCore
import SwiftUI

enum SlackDraftEdits {
    static func bodyKey(_ messageID: String) -> String { "chatSlackDraft.\(messageID).body" }
    static func sentKey(_ messageID: String) -> String { "chatSlackDraft.\(messageID).sent" }
}

struct SlackReplyDraftCard: View {
    @EnvironmentObject private var model: AppModel
    let draft: ChatSlackReplyDraft
    let messageID: String

    var body: some View {
        SlackReplyDraftEditor(runtime: model.slack, draft: draft, messageID: messageID)
    }
}

struct SlackReplyDraftEditor: View {
    @ObservedObject var runtime: SlackRuntime
    let draft: ChatSlackReplyDraft
    let messageID: String
    @AppStorage private var editedText: String?
    @AppStorage private var sentTimestamp: String?
    @AppStorage(SlackDraftFooter.preferenceKey) private var includesFooter = SlackDraftFooter.includesByDefault
    @State private var original: SlackMessage?
    @State private var isSending = false
    @State private var error: String?

    init(runtime: SlackRuntime, draft: ChatSlackReplyDraft, messageID: String) {
        self.runtime = runtime
        self.draft = draft
        self.messageID = messageID
        _editedText = AppStorage(SlackDraftEdits.bodyKey(messageID))
        _sentTimestamp = AppStorage(SlackDraftEdits.sentKey(messageID))
    }

    var body: some View {
        let channel = runtime.draftChannel(draft)
        let text = Binding(get: { editedText ?? draft.body }, set: { editedText = $0 })
        let sent = sentTimestamp != nil
        MessageDraftEditor(title: "Slack reply draft", bodyLabel: "Slack reply", text: text,
                           isLocked: isSending || sent, compact: true) {
            if let channel, let identity = runtime.identity {
                HStack {
                    SlackChannelLink(channel: channel, workspace: draft.workspace)
                    Text(verbatim: "From \(identity.user)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                if let original {
                    let name = runtime.displayName(for: original)
                    HStack(spacing: 6) {
                        SlackAuthorBadge(name: name, photo: original.user.flatMap { runtime.avatars[$0] })
                        Text(verbatim: "\(name): \(SlackMarkup.plain(original.text, names: runtime.names))")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                    SlackThreadContextView(runtime: runtime, message: original, identity: identity)
                }
            } else if !sent {
                Text("The original Slack account or channel is unavailable.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        } actions: {
            if !sent {
                Toggle("Add Agent S footer", isOn: $includesFooter)
                    .help(Text(verbatim: SlackDraftFooter.defaultText))
            }
            Spacer()
            if sent {
                Label("Sent", systemImage: "checkmark.circle")
                    .foregroundStyle(.secondary)
            } else {
                Button(isSending ? "Sending…" : "Send") {
                    let body = SlackDraftFooter.compose(text.wrappedValue, includeFooter: includesFooter)
                    isSending = true
                    error = nil
                    Task {
                        defer { isSending = false }
                        do { sentTimestamp = try await runtime.sendDraft(draft, text: body, messageID: messageID) }
                        catch { self.error = error.localizedDescription }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(channel == nil || original == nil || isSending || outgoing.utf16.count > 4_000
                          || text.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        } status: {
            if let error {
                Text(error).font(.caption).foregroundStyle(.secondary)
            } else if !sent, channel != nil, original == nil {
                Text("The original Slack message is unavailable.")
                    .font(.caption).foregroundStyle(.secondary)
            } else if !sent, outgoing.utf16.count > 4_000 {
                Text("Slack replies can contain up to 4,000 characters.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .task(id: channel) { original = await runtime.draftSource(draft) }
    }

    /// Exactly what gets posted, footer included, so the 4,000-character limit is checked on the real payload.
    private var outgoing: String {
        SlackDraftFooter.compose(editedText ?? draft.body, includeFooter: includesFooter)
    }
}

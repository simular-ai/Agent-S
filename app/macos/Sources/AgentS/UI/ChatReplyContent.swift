import AgentSCore
import AppKit
import OpenUI
import SwiftUI

typealias RequestEmailSend = @MainActor @Sendable (_ messageID: String, _ draft: ChatEmailDraft) -> String?

extension EnvironmentValues {
    @Entry var requestEmailSend: RequestEmailSend? = nil
}

struct ChatReplyContent: View, Equatable {
    let text: String
    let messageID: String
    var mentionFormatting: ChatMentionFormatting? = nil
    var latestBlockOnly = false
    var isEmailDraftEditable = false
    var preparesMarkdownInBackground = false

    var body: some View {
        if !latestBlockOnly, let suggestions = ActionItem.suggestions(in: text) {
            ActionItemSuggestions(suggestions: suggestions)
        } else if !latestBlockOnly, let email = ChatEmailDraft.parseReply(text) {
            VStack(alignment: .leading, spacing: 8) {
                if !email.before.allSatisfy(\.isWhitespace) { markdown(email.before) }
                if isEmailDraftEditable {
                    SavedEmailDraft(draft: email.draft, messageID: messageID)
                } else {
                    ArchivedEmailDraft(draft: email.draft, messageID: messageID)
                }
                if !email.after.allSatisfy(\.isWhitespace) { markdown(email.after) }
            }
        } else if !latestBlockOnly, let reply = ChatSlackReplyDraft(reply: text) {
            SlackReplyDraftCard(draft: reply, messageID: messageID)
        } else {
            markdown(text)
        }
    }

    private func markdown(_ source: String) -> some View {
        ChatMarkdown(markdown: source, mentionFormatting: mentionFormatting, latestBlockOnly: latestBlockOnly,
                     preparesInBackground: preparesMarkdownInBackground).equatable()
    }
}

private struct SavedEmailDraft: View {
    private static let library = OpenUILibrary(root: EmailDraft.self, components: [EmailDraft.self])

    let draft: ChatEmailDraft
    let messageID: String
    @AppStorage private var storedState: String
    @AppStorage private var sendRequested: Bool
    @Environment(\.requestEmailSend) private var requestEmailSend
    @State private var failedToRender = false

    init(draft: ChatEmailDraft, messageID: String) {
        self.draft = draft
        self.messageID = messageID
        let key = EmailDraftEdits.key(for: messageID)
        _storedState = AppStorage(wrappedValue: "", key)
        _sendRequested = AppStorage(wrappedValue: false, "\(key).sendRequested")
    }

    var body: some View {
        if failedToRender {
            Text(draft.plainText).textSelection(.enabled)
        } else {
            OpenUIView(draft.openUISource, isStreaming: false, state: Binding(
                get: { (try? OpenUIState(json: storedState)) ?? OpenUIState([:]) },
                set: { storedState = $0.json }
            ))
            .openUILibrary(Self.library)
            .environment(\.performEmailSend, requestEmailSend.map { request in
                EmailSendControl(requested: sendRequested) { draft in
                    guard !sendRequested else { return nil }
                    if let error = request(messageID, draft) { return error }
                    sendRequested = true
                    return nil
                }
            })
            .onOpenUIError { errors in
                if !errors.isEmpty { failedToRender = true }
            }
        }
    }
}

private struct ArchivedEmailDraft: View {
    let draft: ChatEmailDraft
    @AppStorage private var storedState: String

    init(draft: ChatEmailDraft, messageID: String) {
        self.draft = draft
        _storedState = AppStorage(wrappedValue: "", EmailDraftEdits.key(for: messageID))
    }

    var body: some View {
        let draft = EmailDraftEdits.applying(storedState, to: draft)
        DisclosureGroup {
            Text(verbatim: draft.plainText)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.top, 4)
        } label: {
            Text(verbatim: draft.summary)
        }
    }
}

enum ChatDraftEdits {
    static func revisedText(_ text: String, messageID: String) -> String? {
        switch ChatDraft(reply: text) {
        case .email(let draft):
            guard let state = UserDefaults.standard.string(forKey: EmailDraftEdits.key(for: messageID)),
                  (try? OpenUIState(json: state)) != nil else { return nil }
            return EmailDraftEdits.applying(state, to: draft).plainText
        case .slackReply(let draft):
            guard let body = UserDefaults.standard.string(forKey: SlackDraftEdits.bodyKey(messageID)) else { return nil }
            return draft.reply(with: body)
        case nil:
            return nil
        }
    }
}

enum EmailDraftEdits {
    static func key(for messageID: String) -> String { "chatEmailDraft.\(messageID)" }

    static func applying(_ json: String, to draft: ChatEmailDraft) -> ChatEmailDraft {
        guard let state = try? OpenUIState(json: json) else { return draft }
        return applying(state, to: draft)
    }

    private static func applying(_ state: OpenUIState, to draft: ChatEmailDraft) -> ChatEmailDraft {
        var draft = draft
        draft.recipients = state["recipients"]?[key: "value"]?.stringValue ?? draft.recipients
        draft.subject = state["subject"]?[key: "value"]?.stringValue ?? draft.subject
        draft.body = state["bodyText"]?[key: "value"]?.stringValue ?? draft.body
        return draft
    }
}

private struct EmailSendControl: Sendable {
    let requested: Bool
    let send: @MainActor @Sendable (ChatEmailDraft) -> String?
}

private extension EnvironmentValues {
    @Entry var performEmailSend: EmailSendControl? = nil
}

@OpenUIComponent
struct EmailDraft: View {
    @OpenUIBinding var recipients: String
    @OpenUIBinding var subject: String
    @OpenUIBinding var bodyText: String
    @Environment(\.openURL) private var openURL
    @Environment(\.performEmailSend) private var emailSend
    @State private var copied = false
    @State private var openError: String? = nil
    @State private var sendError: String? = nil

    private var draft: ChatEmailDraft { ChatEmailDraft(recipients: recipients, subject: subject, body: bodyText) }

    var body: some View {
        MessageDraftEditor(title: "Email draft", bodyLabel: "Email body", text: $bodyText.binding) {
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 8) {
                GridRow {
                    Text("To").foregroundStyle(.secondary)
                    TextField("Recipients", text: $recipients.binding, prompt: Text("Email addresses"))
                        .labelsHidden()
                        .accessibilityLabel("Recipients")
                }
                GridRow {
                    Text("Subject").foregroundStyle(.secondary)
                    TextField("Subject", text: $subject.binding)
                        .labelsHidden()
                        .accessibilityLabel("Email subject")
                }
            }
        } actions: {
            Button(copied ? "Copied" : "Copy") {
                NSPasteboard.general.clearContents()
                copied = NSPasteboard.general.setString(draft.plainText, forType: .string)
            }
            Menu("Open in") {
                Button("Mail") { open(draft.mailURL, error: "Couldn’t open the draft in your mail app.") }
                Button("Gmail") { open(draft.gmailURL, error: "Couldn’t open the draft in Gmail.") }
            }
            .fixedSize()
            if let emailSend {
                Spacer()
                Button(emailSend.requested ? "Send requested" : "Send") {
                    sendError = emailSend.send(draft)
                }
                .buttonStyle(.borderedProminent)
                .disabled(emailSend.requested || recipients.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .help("Ask the agent to send this email")
            }
        } status: {
            if let sendError {
                Text(sendError).font(.caption).foregroundStyle(.secondary)
            }
            if let openError {
                Text(openError).font(.caption).foregroundStyle(.secondary)
            }
        }
        .onChange(of: draft) {
            copied = false
            openError = nil
            sendError = nil
        }
    }

    private func open(_ url: URL?, error: String) {
        guard let url else {
            openError = error
            return
        }
        openURL(url) { accepted in openError = accepted ? nil : error }
    }
}

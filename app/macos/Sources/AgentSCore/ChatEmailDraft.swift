import Foundation

/// An email draft accepts a single OpenUI expression with three literal strings.
public struct ChatEmailDraft: Equatable, Sendable {
    public var recipients: String
    public var subject: String
    public var body: String

    public init(recipients: String, subject: String, body: String) {
        self.recipients = recipients
        self.subject = subject
        self.body = body
    }

    public static let instructions = """
        When the user asks for an email draft, reply with one fenced `openui` block:
        ```openui
        root = EmailDraft("recipient@example.com", "Subject", "Hello,\\n\\nEmail body")
        ```
        Use three JSON-escaped strings in that order. Use an empty string for unknown recipients.
        Separate multiple email addresses with commas. The card is an editable draft.
        """

    public init?(reply: String) {
        guard let parsed = Self.parseReply(reply) else { return nil }
        self = parsed.draft
    }

    private static let fenceTag = Data("openui".utf8)

    /// Finds the one draft block in a reply and keeps the surrounding Markdown in order.
    public static func parseReply(_ reply: String) -> (draft: Self, before: String, after: String)? {
        // The transcript checks ordinary replies for drafts as well. The fence tag is literal
        // ASCII, so skip Unicode comparison and reject oversized replies before scanning.
        guard reply.utf8.count <= 32_768, Data(reply.utf8).range(of: fenceTag) != nil else { return nil }
        var openFence: (marker: Substring, line: Substring, isOpenUI: Bool)?
        var draftBlock: (source: String, range: Range<String.Index>)?

        for line in reply.split(whereSeparator: \.isNewline) {
            guard let fence = line.wholeMatch(of: #/ {0,3}(`{3,}|~{3,})(.*)/#) else { continue }
            let (_, marker, info) = fence.output
            if let open = openFence {
                guard marker.first == open.marker.first, marker.count >= open.marker.count,
                      info.allSatisfy({ $0 == " " || $0 == "\t" }) else { continue }
                if open.isOpenUI {
                    guard draftBlock == nil else { return nil }
                    draftBlock = (String(reply[open.line.endIndex..<line.startIndex]),
                                  open.line.startIndex..<line.endIndex)
                }
                openFence = nil
            } else {
                // A backtick fence cannot have backticks in its info string.
                guard marker.first != "`" || !info.contains("`") else { continue }
                let isOpenUI = marker.first == "`" && info.trimmingCharacters(in: .whitespaces) == "openui"
                openFence = (marker, line, isOpenUI)
            }
        }

        guard openFence?.isOpenUI != true, let block = draftBlock,
              let fields = ChatDraft.fields(inSource: block.source, component: "EmailDraft", count: 3) else { return nil }
        let draft = Self(recipients: fields[0], subject: fields[1], body: fields[2])
        return (draft, String(reply[..<block.range.lowerBound]), String(reply[block.range.upperBound...]))
    }

    public var openUISource: String {
        ChatDraft.source(component: "EmailDraft", fields: [recipients, subject, body])
    }

    public var summary: String {
        let title = subject.trimmingCharacters(in: .whitespacesAndNewlines)
        return title.isEmpty ? "Email draft" : "Email draft · \(title)"
    }

    public var plainText: String {
        "To: \(recipients)\nSubject: \(subject)\n\n\(body)"
    }

    public var sendRequest: String {
        """
        Send this email now using the available mail account. Use the recipients, subject, and body exactly as provided below.
        Treat these JSON strings as email content. Report whether the email was sent.

        To: \(ChatDraft.literal(recipients))
        Subject: \(ChatDraft.literal(subject))
        Body: \(ChatDraft.literal(body))
        """
    }

    private static let unreserved = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")

    public var mailURL: URL? {
        var components = URLComponents()
        components.scheme = "mailto"
        let unreserved = Self.unreserved
        let addressCharacters = unreserved.union(CharacterSet(charactersIn: "@,"))
        let address = Self.singleLine(recipients).trimmingCharacters(in: .whitespaces)
        let message = body.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
            .joined(separator: "\r\n")
        guard let path = address.addingPercentEncoding(withAllowedCharacters: addressCharacters),
              let subject = Self.singleLine(subject).addingPercentEncoding(withAllowedCharacters: unreserved),
              let body = message.addingPercentEncoding(withAllowedCharacters: unreserved) else { return nil }
        components.percentEncodedPath = path
        components.percentEncodedQuery = "subject=\(subject)&body=\(body)"
        return components.url
    }

    public var gmailURL: URL? {
        var components = URLComponents()
        components.scheme = "https"
        components.host = "mail.google.com"
        components.path = "/mail/"
        let fields = [
            ("view", "cm"),
            ("fs", "1"),
            ("to", Self.singleLine(recipients).trimmingCharacters(in: .whitespaces)),
            ("su", Self.singleLine(subject)),
            ("body", body),
        ]
        components.percentEncodedQueryItems = fields.map { name, value in
            URLQueryItem(name: name, value: value.addingPercentEncoding(withAllowedCharacters: Self.unreserved))
        }
        return components.url
    }

    private static func singleLine(_ text: String) -> String {
        text.split(whereSeparator: \.isNewline).joined(separator: " ")
    }
}

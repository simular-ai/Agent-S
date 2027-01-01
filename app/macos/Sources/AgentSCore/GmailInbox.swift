import Foundation

public enum GmailInbox {
    public static let resultLimit = 20

    public static func accountAddress(_ input: String) -> String? {
        let address = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard address.wholeMatch(of: #/[a-zA-Z0-9.!#$%&'*+\/=?^_`{|}~-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+/#) != nil else {
            return nil
        }
        return address
    }

    public struct Entry: Identifiable, Sendable {
        public let id: String
        public let item: ActionItem
    }

    public static func entries(from data: Data, account: String) throws -> [Entry] {
        struct Response: Decodable {
            let messages: [Message]
        }
        struct Message: Decodable {
            let id: String
            let threadId: String?
            let internalDateIso: String?
            let from: String?
            let subject: String?
            let body: String?
        }
        let fractional = ISO8601DateFormatter()
        fractional.formatOptions.insert(.withFractionalSeconds)
        let whole = ISO8601DateFormatter()
        var seen = Set<String>()
        return try JSONDecoder().decode(Response.self, from: data).messages.prefix(resultLimit).compactMap { message in
            guard message.id.wholeMatch(of: #/[a-zA-Z0-9_-]+/#) != nil,
                  let thread = message.threadId, thread.wholeMatch(of: #/[a-zA-Z0-9_-]+/#) != nil else {
                return nil
            }
            var link = URLComponents()
            link.scheme = "https"
            link.host = "mail.google.com"
            link.path = "/mail/"
            let unreserved = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-._~"))
            guard let encodedAccount = account.addingPercentEncoding(withAllowedCharacters: unreserved) else { return nil }
            link.percentEncodedQuery = "authuser=" + encodedAccount
            link.fragment = "all/" + thread

            let title = Self.preview(message.subject, limit: 180) ?? "(No subject)"
            let body = Self.preview(message.body, limit: 900) ?? title
            let date = message.internalDateIso.flatMap { fractional.date(from: $0) ?? whole.date(from: $0) }
            guard let url = link.url,
                  let source = ActionItem.Source(author: Self.preview(message.from, limit: 180) ?? "Gmail sender",
                                                 quote: body, url: url, receivedAt: date),
                  seen.insert(message.id).inserted else { return nil }
            return Entry(id: message.id, item: ActionItem(title: title, proposedAction: "", sources: [source]))
        }
    }

    private static func preview(_ text: String?, limit: Int) -> String? {
        guard let text = text?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty else { return nil }
        let end = text.index(text.startIndex, offsetBy: limit, limitedBy: text.endIndex) ?? text.endIndex
        return String(text[..<end]) + (end < text.endIndex ? "…" : "")
    }
}

import Foundation

/// The one line a group-chat member's row shows while it writes.
///
/// The reply joins the transcript when the turn ends, so the row keeps a fixed height instead of
/// streaming paragraphs that replace one another and move the page under the reader.
enum TaskChatLiveStatus {
    /// Longer lines are cut, because the row shows a single line.
    static let limit = 120

    /// The last line of the reply being written, with the Markdown that reads badly in a status removed.
    static func line(in text: String) -> String {
        let last = text.split(whereSeparator: \.isNewline).last { !$0.allSatisfy(\.isWhitespace) }
        let flat = plain(String(last ?? ""))
        guard !flat.isEmpty else { return String(localized: "Writing reply…") }
        return flat.count > limit ? String(flat.prefix(limit)).trimmingCharacters(in: .whitespaces) + "…" : flat
    }

    private static func plain(_ line: String) -> String {
        var text = line.trimmingCharacters(in: .whitespaces)
        // Heading, quote and bullet markers, plus numbered list prefixes.
        while let first = text.first, "#>-*+ ".contains(first) { text.removeFirst() }
        if let dot = text.firstIndex(of: "."), text[text.startIndex..<dot].allSatisfy(\.isNumber),
           text[text.index(after: dot)...].first == " " {
            text = String(text[text.index(dot, offsetBy: 2)...])
        }
        for marker in ["**", "__", "~~", "`"] { text = text.replacingOccurrences(of: marker, with: "") }
        return text.trimmingCharacters(in: .whitespaces)
    }
}

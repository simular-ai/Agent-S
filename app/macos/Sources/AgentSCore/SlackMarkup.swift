import Foundation

/// Slack's `mrkdwn` is not Markdown: a link is `<https://example.com|label>`, a mention is
/// `<@U123>`, emphasis is `*bold*`, `_italic_`, `~strike~`, and `&amp;` stands for `&`.
/// A message card should show what the person wrote, so this turns Slack's text into runs
/// SwiftUI can draw: clickable links, real names, styled emphasis — instead of raw markup.
public enum SlackMarkup {
    /// One run of a message: plain text, or a link and the label a card shows for it.
    public enum Run: Equatable, Sendable {
        case text(String)
        case link(label: String, url: URL)
    }

    /// Characters that mark emphasis in Slack's text.
    static let markers: Set<Character> = ["*", "_", "~", "`"]

    /// Splits Slack text into the pieces a card shows. An ID missing from `names` keeps `@U123`
    /// visible rather than dropping the mention, so nothing silently disappears.
    public static func runs(_ text: String, names: [String: String] = [:]) -> [Run] {
        var runs: [Run] = []
        var pending = ""
        func flush() {
            guard !pending.isEmpty else { return }
            runs.append(.text(pending))
            pending = ""
        }
        var rest = Substring(text)
        while let start = rest.firstIndex(of: "<") {
            pending += unescaped(rest[rest.startIndex..<start])
            guard let end = rest[start...].firstIndex(of: ">") else {
                pending += unescaped(rest[start...])
                rest = rest[rest.endIndex...]
                break
            }
            let inner = String(rest[rest.index(after: start)..<end])
            switch piece(inner, names: names) {
            case .some(.text(let value)):
                pending += value
            case .some(.link(let label, let url)):
                flush()
                runs.append(.link(label: label, url: url))
            case .none:
                pending += "<" + inner + ">"
            }
            rest = rest[rest.index(after: end)...]
        }
        pending += unescaped(rest)
        flush()
        return runs
    }

    /// The author a card shows. A saved message or action item stores the ID Slack sent (`U123`),
    /// so it is looked up in the people cache each time it is drawn; a name already resolved, or a
    /// person Slack will not describe, is shown unchanged.
    public static func authorName(_ stored: String, names: [String: String]) -> String {
        names[stored] ?? stored
    }

    /// The same text with no markup — for prompts, tests and tooltips.
    public static func plain(_ text: String, names: [String: String] = [:]) -> String {
        runs(text, names: names).map { run in
            switch run {
            case .text(let value): return segments(value).map(\.text).joined()
            case .link(let label, _): return label
            }
        }.joined()
    }

    /// The runs as an `AttributedString`: links become clickable, emphasis is styled.
    public static func attributed(_ text: String, names: [String: String] = [:]) -> AttributedString {
        var out = AttributedString()
        for run in runs(text, names: names) {
            switch run {
            case .text(let value):
                for segment in segments(value) where !segment.text.isEmpty {
                    out += styled(segment.text, marker: segment.marker)
                }
            case .link(let label, let url):
                var piece = AttributedString(label)
                piece.link = url
                out += piece
            }
        }
        return out
    }

    /// Emphasis inside one text run, as its content and the marker that wrapped it.
    public static func segments(_ text: String) -> [(text: String, marker: Character?)] {
        var found: [(text: String, marker: Character?)] = []
        var pending = ""
        func flush() {
            guard !pending.isEmpty else { return }
            found.append((pending, nil))
            pending = ""
        }
        var rest = Substring(text)
        while let start = rest.firstIndex(where: { markers.contains($0) }) {
            let marker = rest[start]
            pending += rest[rest.startIndex..<start]
            let after = rest.index(after: start)
            // A marker only styles when the same marker closes it on the same line.
            if let end = rest[after...].firstIndex(where: { $0 == marker || $0.isNewline }),
               rest[end] == marker, end > after {
                let content = rest[after..<end]
                // A marker on its own, as in "2 * 3 * 4", is arithmetic, not emphasis.
                if let first = content.first, let last = content.last,
                   !first.isWhitespace, !last.isWhitespace {
                    flush()
                    found.append((String(content), marker))
                    rest = rest[rest.index(after: end)...]
                    continue
                }
            }
            pending.append(marker)
            rest = rest[after...]
        }
        pending += rest
        flush()
        return found
    }

    private static func styled(_ text: String, marker: Character?) -> AttributedString {
        var piece = AttributedString(text)
        switch marker {
        case "*": piece.inlinePresentationIntent = .stronglyEmphasized
        case "_": piece.inlinePresentationIntent = .emphasized
        case "~": piece.inlinePresentationIntent = .strikethrough
        case "`": piece.inlinePresentationIntent = .code
        default: break
        }
        return piece
    }

    /// One `<…>` token: a mention, a channel, or a link. `nil` means "not markup we know",
    /// and the caller shows it exactly as Slack sent it.
    private static func piece(_ inner: String, names: [String: String]) -> Run? {
        let parts = inner.split(separator: "|", maxSplits: 1, omittingEmptySubsequences: false)
        guard let first = parts.first else { return nil }
        let target = String(first)
        let label = parts.count > 1 ? String(parts[1]) : nil
        let shown = label.flatMap { $0.isEmpty ? nil : $0 }
        if target.hasPrefix("@") {
            let id = String(target.dropFirst())
            return .text("@" + (names[id] ?? id))
        }
        if target.hasPrefix("#") {
            let id = String(target.dropFirst())
            return .text("#" + (shown ?? id))
        }
        if target.hasPrefix("!") {
            let name = target.dropFirst()
            if name.hasPrefix("subteam^") {
                return .text(shown ?? ("@" + name.dropFirst("subteam^".count)))
            }
            return .text("@" + name)
        }
        if target.hasPrefix("mailto:") {
            let address = String(target.dropFirst("mailto:".count))
            guard let url = URL(string: "mailto:" + address) else { return nil }
            return .link(label: shown ?? address, url: url)
        }
        guard let url = URL(string: target), let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https", let host = url.host, !host.isEmpty else { return nil }
        return .link(label: shown ?? target, url: url)
    }

    private static func unescaped(_ text: Substring) -> String {
        text.replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&amp;", with: "&")
    }
}

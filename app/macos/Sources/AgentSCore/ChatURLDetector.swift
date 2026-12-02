import Foundation

/// Finds bare web addresses in chat text so the chat can draw them as links.
///
/// Markdown only makes a link out of `[label](url)` or `<https://…>`; a URL typed plainly in a
/// sentence stays literal text. Replies are written by a model that usually drops the brackets, so
/// their links arrived as unclickable text. This finds those bare addresses; the view turns each
/// one into a link, and code spans and code blocks are never passed through it.
public enum ChatURLDetector {
    /// Only the prefixes people write without brackets. Case-insensitive.
    static let prefixes = ["https://", "http://", "www."]

    /// What a link should open: a bare `www.` address needs its scheme spelled out first.
    public static func destination(for text: String) -> String {
        if text.lowercased().hasPrefix("www.") { return "https://" + text }
        return text
    }

    /// Every bare address in `text`, in order and non-overlapping. A range covers exactly the
    /// address: trailing sentence punctuation and unbalanced closing brackets stay outside it.
    public static func ranges(in text: String) -> [Range<String.Index>] {
        guard !text.isEmpty else { return [] }
        let characters = Array(text)
        var results: [Range<String.Index>] = []
        var cursor = 0
        while cursor < characters.count {
            guard let start = prefixStart(characters, at: cursor) else { break }
            guard let end = addressEnd(characters, from: start), end > start else {
                cursor = start + 1
                continue
            }
            results.append(range(start..<end, in: text))
            cursor = end
        }
        return results
    }

    // MARK: - Markdown destinations

    /// An absolute path in a Markdown link needs a file URL before macOS can open it.
    public static func localFileURL(for destination: String) -> URL? {
        guard (destination.hasPrefix("/") && !destination.hasPrefix("//")) || destination.hasPrefix("~/")
        else { return nil }

        var path = destination
        // Chat replies can append a source line (and column) to a path. Strip those
        // before decoding so an escaped colon in an actual filename stays intact.
        if let location = path.firstMatch(of: /:[0-9]+(?::[0-9]+)?$/) {
            path.removeSubrange(location.range)
        }
        path = path.removingPercentEncoding ?? path
        path = (path as NSString).expandingTildeInPath
        return URL(fileURLWithPath: path)
    }

    public static func normalizingFileLinks(in content: AttributedString) -> AttributedString {
        var normalized = content
        for run in content.runs {
            if let destination = run.link, let fileURL = localFileURL(for: destination.absoluteString) {
                normalized[run.range].link = fileURL
            }
        }
        return normalized
    }

    // MARK: - Parsed text

    /// `content` with each bare address in its prose turned into a link.
    ///
    /// Only a plain address in prose is linkified. Text the markdown already made a link keeps its
    /// own destination, and text inside an inline code span stays literal, so `[https://a.example](https://b.example)`
    /// still opens `b.example` and `` `https://a.example` `` stays code.
    public static func addingLinks(to content: AttributedString) -> AttributedString {
        var content = content
        for address in ranges(in: String(content.characters)) {
            guard let range = Range(address, in: content),
                  !carriesLinkOrCode(range, in: content),
                  let url = URL(string: destination(for: String(content[range].characters)))
            else { continue }
            content[range].link = url
        }
        return content
    }

    /// Whether any run overlapping `range` already carries a link or is inline code. Either way the
    /// address is not ours to rewrite, so the whole address is left alone.
    private static func carriesLinkOrCode(_ range: Range<AttributedString.Index>, in content: AttributedString) -> Bool {
        content.runs.contains { run in
            run.range.overlaps(range) && (run.link != nil || run.inlinePresentationIntent?.contains(.code) == true)
        }
    }

    // MARK: - Scanning

    /// The index where an address may begin, at or after `cursor`, that also starts a word.
    private static func prefixStart(_ characters: [Character], at cursor: Int) -> Int? {
        var index = cursor
        while index < characters.count {
            // Every prefix starts with `h` or `w`, so most characters need no further test.
            let character = characters[index]
            if character == "h" || character == "H" || character == "w" || character == "W",
               prefixes.contains(where: { matches(characters, at: index, prefix: $0) }),
               index == 0 || !isWordCharacter(characters[index - 1]) {
                return index
            }
            index += 1
        }
        return nil
    }

    private static func matches(_ characters: [Character], at index: Int, prefix: String) -> Bool {
        let prefixCharacters = Array(prefix)
        guard index + prefixCharacters.count <= characters.count else { return false }
        for offset in 0..<prefixCharacters.count {
            if Character(characters[index + offset].lowercased()) != prefixCharacters[offset] { return false }
        }
        return true
    }

    /// Where the address that starts at `start` ends, or nil when it is not a usable address.
    private static func addressEnd(_ characters: [Character], from start: Int) -> Int? {
        var end = start
        while end < characters.count {
            let character = characters[end]
            if character.isWhitespace || character == "<" || character == ">" || character == "\"" { break }
            end += 1
        }
        while end > start, isTrailingPunctuation(characters[start..<end]) {
            end -= 1
        }
        return hasHost(characters, from: start, to: end) ? end : nil
    }

    /// A period, comma or closing bracket at the end of an address is the sentence's, not the URL's.
    private static func isTrailingPunctuation(_ address: ArraySlice<Character>) -> Bool {
        guard let last = address.last else { return false }
        switch last {
        case ".", ",", ";", ":", "!", "?", "'", "`", "*", "_", "~", "…":
            return true
        case ")", "]":
            // Keep the bracket when it closes one the address opened: wiki/Title_(disambiguation).
            let open: Character = last == ")" ? "(" : "["
            return address.filter { $0 == last }.count > address.filter { $0 == open }.count
        default:
            return false
        }
    }

    /// Something has to look like a host: a dot in it, a port, or `localhost`.
    private static func hasHost(_ characters: [Character], from start: Int, to end: Int) -> Bool {
        guard end > start, let prefix = prefixes.first(where: { matches(characters, at: start, prefix: $0) }) else {
            return false
        }
        let hostStart = start + prefix.count
        // Trimming can shrink the address back to just its prefix, e.g. `www.`.
        guard end > hostStart else { return false }
        var host = ""
        for character in characters[hostStart..<end] {
            if character == "/" || character == "?" || character == "#" { break }
            host.append(character)
        }
        guard !host.isEmpty else { return false }
        if let colon = host.firstIndex(of: ":"), host[host.index(after: colon)...].allSatisfy({ $0.isNumber }) {
            return Int(host[host.index(after: colon)...]) != nil
        }
        if host.lowercased() == "localhost" { return true }
        guard host.contains("."), !host.hasPrefix("."), !host.hasSuffix(".") else { return false }
        guard let tld = host.split(separator: ".").last, tld.count >= 2 else { return false }
        return tld.allSatisfy { $0.isLetter || $0.isNumber || $0 == "-" }
    }

    private static func isWordCharacter(_ character: Character) -> Bool {
        character.isLetter || character.isNumber || character == "_" || character == "@"
    }

    private static func range(_ offsets: Range<Int>, in text: String) -> Range<String.Index> {
        let start = text.index(text.startIndex, offsetBy: offsets.lowerBound)
        let end = text.index(text.startIndex, offsetBy: offsets.upperBound)
        return start..<end
    }
}

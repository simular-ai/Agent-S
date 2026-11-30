import Foundation

/// A one-line, markdown-free version of chat text: what the sidebar shows under each agent's name.
///
/// Chat text is markdown, so a raw preview leaks its syntax (`**Hard call first…`). A sidebar row
/// has room for one truncated line, so this keeps the words and drops what only exists to be
/// rendered: emphasis and code markers, heading and list prefixes, link targets, images and
/// inline HTML.
public enum PlainTextPreview {
    /// A row shows one truncated line, so there is no point reading all of a long reply.
    static let scanLimit = 1_000
    /// What a row can show, with room to spare for its accessibility value.
    public static let textLimit = 280

    public static func line(_ source: String) -> String {
        var text = source
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
        if text.count > scanLimit { text = String(text.prefix(scanLimit)) }
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false).compactMap { block(String($0)) }
        let collapsed = inline(lines.joined(separator: " "))
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
        return truncate(collapsed)
    }

    // MARK: - Block markers

    /// One source line without its block-level markdown. Nil when it carries no words.
    private static func block(_ line: String) -> String? {
        var rest = Substring(line).drop(while: \.isWhitespace)
        while let remaining = marker(rest) {
            rest = remaining.drop(while: \.isWhitespace)
        }
        let text = rest.trimmingCharacters(in: .whitespaces)
        return text.isEmpty ? nil : text
    }

    /// The line after its leading block marker ("#", ">", "- ", "1. ", "- [ ] ", a fence), if it has one.
    private static func marker(_ line: Substring) -> Substring? {
        guard let first = line.first else { return nil }
        switch first {
        case "`", "~":
            // A code fence carries no words of its own; the code inside stays as text.
            guard line.hasPrefix("```") || line.hasPrefix("~~~") else { return nil }
            return line.drop(while: { $0 == "`" || $0 == "~" })
        case ">":
            return line.dropFirst()
        case "#":
            let rest = line.drop(while: { $0 == "#" })
            return rest.isEmpty || rest.first == " " ? rest : nil
        case "-", "*", "+":
            let rest = line.dropFirst()
            if rest.isEmpty || rest.first!.isWhitespace {
                var body = rest.drop(while: \.isWhitespace)
                if body.hasPrefix("[ ]") || body.hasPrefix("[x]") || body.hasPrefix("[X]") { body = body.dropFirst(3) }
                return body
            }
            // "---", "***", "___" are rules, not words.
            if line.allSatisfy({ $0 == first || $0.isWhitespace }), line.count >= 3 { return "" }
            return nil
        case "_":
            if line.allSatisfy({ $0 == "_" || $0.isWhitespace }), line.count >= 3 { return "" }
            return nil
        default:
            guard first.isNumber else { return nil }
            let rest = line.drop(while: \.isNumber)
            guard let punctuation = rest.first, punctuation == "." || punctuation == ")" else { return nil }
            let body = rest.dropFirst()
            return body.isEmpty || body.first!.isWhitespace ? body : nil
        }
    }

    // MARK: - Inline markers

    private struct Replacement {
        let text: String
        let end: Int
    }

    /// Characters markdown lets you escape with a backslash.
    private static let escapable = Set("\\`*_{}[]()#+-.!~|<>\"'$%&,:;=?@^")

    private static func inline(_ source: String, depth: Int = 0) -> String {
        let characters = Array(source)
        var out = ""
        out.reserveCapacity(characters.count)
        var index = 0
        while index < characters.count {
            let character = characters[index]
            switch character {
            case "\\" where index + 1 < characters.count && escapable.contains(characters[index + 1]):
                out.append(characters[index + 1])
                index += 2
            case "`":
                // Code spans keep their text and lose their backticks.
                index += run(of: "`", in: characters, from: index)
            case "*", "_", "~":
                let length = run(of: character, in: characters, from: index)
                let before = index > 0 ? characters[index - 1] : nil
                let after = index + length < characters.count ? characters[index + length] : nil
                if isMarker(character, before: before, after: after, length: length) {
                    index += length
                } else {
                    out.append(contentsOf: repeatElement(character, count: length))
                    index += length
                }
            case "!" where index + 1 < characters.count && characters[index + 1] == "[":
                // A chat image already renders above the text; its alt text is noise here.
                if let end = imageEnd(characters, from: index + 1) {
                    index = end
                } else {
                    out.append(character)
                    index += 1
                }
            case "[":
                if depth < 3, let link = link(characters, from: index, depth: depth) {
                    out += link.text
                    index = link.end
                } else {
                    out.append(character)
                    index += 1
                }
            case "<":
                if let tag = angle(characters, from: index) {
                    out += tag.text
                    index = tag.end
                } else {
                    out.append(character)
                    index += 1
                }
            default:
                out.append(character)
                index += 1
            }
        }
        return out
    }

    private static func run(of character: Character, in characters: [Character], from start: Int) -> Int {
        var end = start
        while end < characters.count, characters[end] == character { end += 1 }
        return end - start
    }

    /// Emphasis, strong and strikethrough markers are punctuation, not words.
    private static func isMarker(_ character: Character, before: Character?, after: Character?, length: Int) -> Bool {
        // "~/Workspace" and "a ~ b" keep their tilde; only "~~struck~~" is markup.
        if character == "~" { return length >= 2 }
        let spacedBefore = before == nil || before!.isWhitespace
        let spacedAfter = after == nil || after!.isWhitespace
        if spacedBefore && spacedAfter { return false }  // "2 * 3"
        // Intraword underscores are literal, so snake_case and URLs survive.
        if character == "_", let before, let after,
           (before.isLetter || before.isNumber), (after.isLetter || after.isNumber) { return false }
        return true
    }

    /// "[label](target)" → the label, as markdown renders it. Nil when it is not a link.
    private static func link(_ characters: [Character], from start: Int, depth: Int) -> Replacement? {
        guard let close = characters[(start + 1)...].firstIndex(of: "]") else { return nil }
        guard close + 1 < characters.count, characters[close + 1] == "(" else { return nil }
        guard let end = closingParen(characters, from: close + 2) else { return nil }
        let label = String(characters[(start + 1)..<close])
        return Replacement(text: inline(label, depth: depth + 1), end: end)
    }

    /// "![alt](target)" → nothing.
    private static func imageEnd(_ characters: [Character], from start: Int) -> Int? {
        guard let close = characters[start...].firstIndex(of: "]") else { return nil }
        guard close + 1 < characters.count, characters[close + 1] == "(" else { return nil }
        return closingParen(characters, from: close + 2)
    }

    private static func closingParen(_ characters: [Character], from start: Int) -> Int? {
        var depth = 1
        var index = start
        while index < characters.count {
            if characters[index] == "(" { depth += 1 }
            if characters[index] == ")" {
                depth -= 1
                if depth == 0 { return index + 1 }
            }
            index += 1
        }
        return nil
    }

    /// "<br>" is a tag to drop; "<https://example.com>" keeps its URL.
    private static func angle(_ characters: [Character], from start: Int) -> Replacement? {
        guard let close = characters[(start + 1)...].firstIndex(of: ">"), close > start + 1 else { return nil }
        let inner = String(characters[(start + 1)..<close])
        guard !inner.contains(where: \.isWhitespace) else { return nil }
        let isLink = inner.hasPrefix("http://") || inner.hasPrefix("https://") || inner.hasPrefix("mailto:")
        return Replacement(text: isLink ? inner : "", end: close + 1)
    }

    private static func truncate(_ text: String) -> String {
        guard text.count > textLimit else { return text }
        var cut = String(text.prefix(textLimit))
        if let space = cut.lastIndex(of: " "),
           cut.distance(from: cut.startIndex, to: space) > textLimit / 2 {
            cut = String(cut[..<space])
        }
        return cut + "…"
    }
}

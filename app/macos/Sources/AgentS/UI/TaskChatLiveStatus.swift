import Foundation

/// The one line a group-chat member's row shows while it writes.
///
/// The reply joins the transcript when the turn ends, so the row keeps a fixed height instead of
/// streaming paragraphs that replace one another and move the page under the reader.
enum TaskChatLiveStatus {
    /// Longer lines are cut, because the row shows a single line.
    static let limit = 120

    @MainActor
    static func status(for session: AgentSession, needsApproval: Bool) -> String {
        if session.isStopping { return String(localized: "Stopping…") }
        if needsApproval { return String(localized: "Needs approval") }
        return status(in: session.items, isRunning: session.isRunning)
    }

    /// Read only the end of the current turn. The expanded activity view builds the full transcript.
    static func status(in items: [ChatItem], isRunning: Bool) -> String {
        var foundActivity = false
        for item in items.reversed() {
            if item.isBlankAssistantMessage { continue }
            if case let .step(_, done, failed, _) = item.kind {
                foundActivity = true
                if isRunning, !done, !failed { return item.activityStepTitle ?? "Activity" }
                continue
            }
            if foundActivity || (item.kind == .user && item.isSteering != true) { break }
            if item.kind == .agent { return line(in: item.text) }
        }
        return String(localized: "Thinking…")
    }

    /// The last line of the reply being written, with the Markdown that reads badly in a status removed.
    static func line(in text: String) -> String {
        guard let end = text.lastIndex(where: { !$0.isWhitespace }) else {
            return String(localized: "Writing reply…")
        }
        let newline = text[..<end].lastIndex(where: \.isNewline)
        let start = newline.map { text.index(after: $0) } ?? text.startIndex
        let flat = plain(String(text[start...end]))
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

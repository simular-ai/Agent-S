import Foundation

/// The subtle attribution line Agent S appends when it sends a Slack message on the user's behalf.
///
/// Slack renders `_text_` as italics, so the footer reads as a caption under the reply rather than
/// competing with it. It is deliberately plain text: a real `@Agent S` mention pill would need an
/// app user ID installed in that workspace, and a mention that does not resolve renders as a broken
/// grey `@Agent S` instead of the blue pill the user saw in other assistants.
public enum SlackDraftFooter {
    /// The wording and markup appended to outgoing Slack messages.
    public static let defaultText = "_Sent via Agent S_"
    /// Default for the per-draft toggle, so a reply is attributed unless the user turns it off.
    public static let includesByDefault = true
    /// User-defaults key backing the toggle, shared by every Slack draft surface so one choice sticks.
    public static let preferenceKey = "slackDraft.includesFooter"

    /// The text actually posted to Slack: the reply, then the footer separated by a blank line.
    ///
    /// Trailing whitespace is trimmed first so the body and footer are never separated by a run of
    /// empty lines when the user has edited the draft, and an empty body stays empty (no footer-only
    /// message is ever sent).
    public static func compose(_ body: String, includeFooter: Bool, footer: String = defaultText) -> String {
        let text = body.trimmingCharacters(in: .whitespacesAndNewlines)
        guard includeFooter, !text.isEmpty else { return text }
        return text + "\n\n" + footer.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

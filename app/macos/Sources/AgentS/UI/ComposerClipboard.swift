import AppKit
import WebKit

@MainActor
enum ComposerClipboard {
    static func linkedText(from pasteboard: NSPasteboard) -> String? {
        for (pasteboardType, documentType): (NSPasteboard.PasteboardType, NSAttributedString.DocumentType)
            in [(.rtf, .rtf), (.rtfd, .rtfd), (.html, .html)] {
            guard let data = pasteboard.data(forType: pasteboardType) else { continue }
            var options: [NSAttributedString.DocumentReadingOptionKey: Any] = [.documentType: documentType]
            if documentType == .html {
                let preferences = WebPreferences()
                preferences.isJavaScriptEnabled = false
                options[.webPreferences] = preferences
                options[.webResourceLoadDelegate] = ClipboardResourceBlocker()
            }
            if let richText = try? NSAttributedString(data: data, options: options, documentAttributes: nil),
               let text = markdownLinks(in: richText) {
                return text
            }
        }
        return nil
    }

    private static func markdownLinks(in richText: NSAttributedString) -> String? {
        let fullRange = NSRange(location: 0, length: richText.length)
        let text = NSMutableString(string: richText.string)
        var foundLink = false
        richText.enumerateAttribute(.link, in: fullRange, options: .reverse) { value, range, _ in
            let destination = (value as? URL)?.absoluteString ?? value as? String
            guard let destination, let url = URL(string: destination), url.scheme != nil else { return }
            let label = text.substring(with: range)
            guard !label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
            let escapedLabel = escape(label, characters: "\\[]*_`~<>&")
            let escapedDestination = escape(url.absoluteString, characters: "\\&")
            text.replaceCharacters(in: range, with: "[\(escapedLabel)](<\(escapedDestination)>)")
            foundLink = true
        }
        return foundLink ? String(text) : nil
    }

    private static func escape(_ text: String, characters: String) -> String {
        text.map { characters.contains($0) ? "\\\($0)" : String($0) }.joined()
    }
}

// Parsing copied HTML only needs the markup already on the clipboard.
private final class ClipboardResourceBlocker: NSObject {
    @objc(webView:resource:willSendRequest:redirectResponse:fromDataSource:)
    func blockResource(_ webView: AnyObject, resource: Any, request: URLRequest,
                       redirectResponse: URLResponse?, dataSource: AnyObject) -> URLRequest? {
        // WebKit assigns about:blank to the pasted document itself.
        request.url?.absoluteString == "about:blank" ? request : nil
    }
}

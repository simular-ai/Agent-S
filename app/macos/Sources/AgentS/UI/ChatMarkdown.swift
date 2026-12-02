import AgentSCore
import AppKit
import struct Markdown.Document
import struct Markdown.HTMLBlock
import struct Markdown.InlineHTML
import protocol Markdown.Markup
import SwiftMarkdownView
import SwiftUI

struct ChatMarkdown: View {
    let markdown: String
    var mentionRanges: ((String) -> [Range<String.Index>])? = nil
    var compact = false

    var body: some View {
        let blocks = MarkdownContent(parsing: markdown).blocks.map { $0.forChat(mentionRanges: mentionRanges) }
        if Self.containsRawHTML(markdown) || (blocks.isEmpty && !markdown.isEmpty) {
            Text(fallbackText).textSelection(.enabled)
        } else {
            formattedReply(blocks)
                .frame(maxWidth: compact ? compactWidth(for: blocks) : nil, alignment: .leading)
        }
    }

    private func compactWidth(for blocks: [MarkdownBlock]) -> CGFloat? {
        // The selectable text view fills its proposed width. Measure short plain text
        // so the reply control can sit next to the text.
        guard blocks.count == 1, case let .paragraph(inlines) = blocks[0],
              inlines.count == 1, case let .text(text) = inlines[0], text.utf16.count <= 512 else { return nil }
        return ceil((text as NSString).size(withAttributes: [.font: Self.theme.baseFont]).width) + 2
    }

    private var fallbackText: AttributedString {
        var content = (try? AttributedString(markdown: markdown,
            options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(markdown)
        if let mentionRanges {
            for mention in mentionRanges(String(content.characters)) {
                guard let range = Range(mention, in: content) else { continue }
                for run in Array(content[range].runs) where run.link == nil && run.inlinePresentationIntent?.contains(.code) != true {
                    var style = run.inlinePresentationIntent ?? []
                    style.insert(.stronglyEmphasized)
                    content[run.range].inlinePresentationIntent = style
                }
            }
        }
        let linked = ChatURLDetector.addingLinks(to: content)
        return ChatURLDetector.normalizingFileLinks(in: linked)
    }

    private func formattedReply(_ blocks: [MarkdownBlock]) -> some View {
        let codeBlocks = blocks.flatMap(\.codeBlocks)

        return VStack(alignment: .leading, spacing: 4) {
            MarkdownSelectableText(MarkdownContent(blocks: blocks), theme: Self.theme)
                .markdownImagePolicy(.bundleOnly)

            if !codeBlocks.isEmpty {
                HStack {
                    Spacer()
                    if codeBlocks.count == 1, let block = codeBlocks.first {
                        Button { copy(block.code) } label: { copyLabel }
                            .buttonStyle(.borderless)
                            .help("Copy code")
                    } else {
                        Menu {
                            ForEach(Array(codeBlocks.enumerated()), id: \.offset) { index, block in
                                Button("Copy \(block.language ?? "code") block \(index + 1)") { copy(block.code) }
                            }
                        } label: { copyLabel }
                            .menuStyle(.borderlessButton)
                            .menuIndicator(.hidden)
                            .help("Copy a code block")
                    }
                }
                .foregroundStyle(.secondary)
            }
        }
    }

    /// SwiftMarkdownView omits raw HTML nodes, which can include reply text in a block.
    private static func containsRawHTML(_ source: String) -> Bool {
        guard source.contains("<") else { return false }
        var pending: [any Markup] = [Document(parsing: source)]
        while let node = pending.popLast() {
            if node is HTMLBlock || node is InlineHTML { return true }
            pending.append(contentsOf: node.children)
        }
        return false
    }

    private var copyLabel: some View {
        Label("Copy code", systemImage: "document.on.document").labelStyle(.iconOnly)
    }

    private func copy(_ code: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(code, forType: .string)
    }

    private static let theme = MarkdownTextTheme(
        baseFont: .systemFont(ofSize: 13),
        codeFont: .monospacedSystemFont(ofSize: 12, weight: .regular),
        textColor: .labelColor,
        secondaryColor: .secondaryLabelColor,
        headingColor: .labelColor,
        linkColor: .linkColor,
        inlineCodeForeground: .labelColor,
        inlineCodeBackground: .labelColor.withAlphaComponent(0.06),
        codeBlockBackground: .labelColor.withAlphaComponent(0.06),
        quoteBarColor: .tertiaryLabelColor,
        ruleColor: .separatorColor,
        paragraphSpacing: 9,
        lineHeightMultiple: 1.15,
        indentStep: 18,
        headingSizes: [20, 17, 15, 13, 13, 13],
        headingWeight: .semibold
    )
}

private extension MarkdownBlock {
    /// Preserve reply line breaks and keep image and diagram content readable without fetching it.
    func forChat(mentionRanges: ((String) -> [Range<String.Index>])?) -> Self {
        func inlinesForChat(_ inlines: [MarkdownInline]) -> [MarkdownInline] {
            inlines.flatMap { $0.forChat(mentionRanges: mentionRanges) }
        }

        func itemForChat(_ item: ListItem) -> ListItem {
            ListItem(blocks: item.blocks.map { $0.forChat(mentionRanges: mentionRanges) }, isChecked: item.isChecked)
        }

        switch self {
        case let .paragraph(inlines):
            return .paragraph(inlinesForChat(inlines))
        case let .heading(level, inlines):
            return .heading(level: level, content: inlinesForChat(inlines))
        case let .aside(kind, blocks):
            return .aside(kind: kind, content: blocks.map { $0.forChat(mentionRanges: nil) })
        case let .unorderedList(items):
            return .unorderedList(items.map(itemForChat))
        case let .orderedList(start, items):
            return .orderedList(start: start, items: items.map(itemForChat))
        case let .table(table):
            return .table(TableData(
                headerRow: .init(cells: table.headerRow.cells.map(inlinesForChat)),
                bodyRows: table.bodyRows.map { row in .init(cells: row.cells.map(inlinesForChat)) },
                columnAlignments: table.columnAlignments
            ))
        case let .mermaid(source):
            return .codeBlock(language: "mermaid", code: source)
        case .codeBlock, .math, .thematicBreak:
            return self
        }
    }

    var codeBlocks: [(language: String?, code: String)] {
        switch self {
        case let .codeBlock(language, code):
            return [(language, code)]
        case let .aside(_, blocks):
            return blocks.flatMap(\.codeBlocks)
        case let .unorderedList(items), let .orderedList(_, items):
            return items.flatMap { $0.blocks.flatMap(\.codeBlocks) }
        default:
            return []
        }
    }
}

private extension MarkdownInline {
    /// `linkifying` is false for the text inside a markdown link: the link already has its own
    /// destination, and a bare address shown as its label must not replace it.
    func forChat(mentionRanges: ((String) -> [Range<String.Index>])?, linkifying: Bool = true) -> [Self] {
        switch self {
        case .softBreak:
            return [.hardBreak]
        case let .image(_, alt, _):
            return [.text(alt.isEmpty ? "[Image]" : "[Image: \(alt)]")]
        case let .emphasis(inlines):
            return [.emphasis(inlines.flatMap { $0.forChat(mentionRanges: mentionRanges, linkifying: linkifying) })]
        case let .strong(inlines):
            return [.strong(inlines.flatMap { $0.forChat(mentionRanges: nil, linkifying: linkifying) })]
        case let .strikethrough(inlines):
            return [.strikethrough(inlines.flatMap { $0.forChat(mentionRanges: mentionRanges, linkifying: linkifying) })]
        case let .link(destination, title, inlines):
            return [.link(
                destination: ChatURLDetector.localFileURL(for: destination)?.absoluteString ?? destination,
                title: title,
                content: inlines.flatMap { $0.forChat(mentionRanges: nil, linkifying: false) }
            )]
        case let .text(text):
            guard linkifying else { return [.text(text)] }
            // A model writes most of its links as a bare address, which markdown keeps as text.
            let mentions = mentionRanges.flatMap { text.contains("@") ? $0(text) : [] } ?? []
            var inlines: [Self] = []
            var start = text.startIndex
            for mention in mentions where mention.lowerBound >= start {
                if start < mention.lowerBound { inlines += Self.linkified(String(text[start..<mention.lowerBound])) }
                inlines.append(.strong([.text(String(text[mention]))]))
                start = mention.upperBound
            }
            if start < text.endIndex { inlines += Self.linkified(String(text[start...])) }
            return inlines
        case .code, .inlineMath, .hardBreak:
            return [self]
        }
    }

    /// `text` with each bare web address made into a link that shows the address as its own label.
    private static func linkified(_ text: String) -> [MarkdownInline] {
        let addresses = ChatURLDetector.ranges(in: text)
        guard !addresses.isEmpty else { return text.isEmpty ? [] : [.text(text)] }
        var inlines: [MarkdownInline] = []
        var start = text.startIndex
        for address in addresses {
            if start < address.lowerBound { inlines.append(.text(String(text[start..<address.lowerBound]))) }
            let label = String(text[address])
            if let url = URL(string: ChatURLDetector.destination(for: label)) {
                inlines.append(.link(destination: url.absoluteString, title: nil, content: [.text(label)]))
            } else {
                inlines.append(.text(label))
            }
            start = address.upperBound
        }
        if start < text.endIndex { inlines.append(.text(String(text[start...]))) }
        return inlines
    }
}

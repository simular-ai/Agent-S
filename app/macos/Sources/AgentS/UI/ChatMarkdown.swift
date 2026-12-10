import AgentSCore
import AppKit
import struct Markdown.Document
import struct Markdown.HTMLBlock
import struct Markdown.InlineHTML
import protocol Markdown.Markup
import SwiftMarkdownView
import SwiftUI

struct ChatMentionFormatting: Equatable {
    let members: [TaskChatMember]
    let reservedHandles: Set<String>

    func ranges(in text: String) -> [Range<String.Index>] {
        TaskChatRouting.mentionRanges(in: text, members: members, reservedHandles: reservedHandles)
    }
}

struct ChatMarkdown: View {
    let markdown: String
    var mentionFormatting: ChatMentionFormatting? = nil
    var latestBlockOnly = false

    var body: some View {
        let content = preparedContent()
        if let fallback = content.fallback {
            Text(fallback).textSelection(.enabled)
        } else {
            formattedReply(content)
        }
    }

    private func preparedContent() -> PreparedContent {
        let key = "\(latestBlockOnly):\(markdown)" as NSString
        if let cached = Self.cache.object(forKey: key), cached.mentionFormatting == mentionFormatting {
            return cached
        }

        let content: PreparedContent
        // SwiftMarkdownView omits raw HTML nodes, which can include reply text in a block.
        let blocks = Self.containsRawHTML(markdown) ? [] : MarkdownContent(parsing: markdown).blocks
        if blocks.isEmpty && !markdown.isEmpty {
            let source = latestBlockOnly ? latestFallbackParagraph : markdown
            content = PreparedContent(mentionFormatting: mentionFormatting, fallback: fallbackText(source))
        } else {
            let visibleBlocks = latestBlockOnly ? blocks.suffix(1) : blocks[...]
            let formatted = visibleBlocks.map { $0.forChat(mentionRanges: mentionFormatting?.ranges(in:)) }
            content = PreparedContent(mentionFormatting: mentionFormatting, blocks: formatted)
        }
        Self.cache.setObject(content, forKey: key, cost: markdown.utf8.count)
        return content
    }

    private var latestFallbackParagraph: String {
        let lines = markdown.trimmingCharacters(in: .whitespacesAndNewlines)
            .split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        let boundary = lines.lastIndex { $0.allSatisfy(\.isWhitespace) }
        let start = boundary.map { lines.index(after: $0) } ?? lines.startIndex
        return lines[start...].joined(separator: "\n")
    }

    private func fallbackText(_ source: String) -> AttributedString {
        Self.inlineAttributed(source, mentionFormatting: mentionFormatting)
    }

    /// Inline-only formatting: links, emphasis, code and bolded mentions as styled runs. Quote cards
    /// reuse it because their text has to stay line-clampable, which the block renderer above is not.
    static func inlineAttributed(_ source: String,
                                 mentionFormatting: ChatMentionFormatting? = nil) -> AttributedString {
        var content = (try? AttributedString(markdown: source,
            options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(source)
        if let mentionFormatting {
            for mention in mentionFormatting.ranges(in: String(content.characters)) {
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

    private func formattedReply(_ content: PreparedContent) -> some View {
        let codeBlocks = content.codeBlocks
        let reply = MarkdownSelectableText(content.markdown, theme: Self.theme)
            .markdownImagePolicy(.bundleOnly)

        return VStack(alignment: .leading, spacing: 4) {
            ReplyLayout(content: content) {
                reply.hidden()

                GeometryReader { geometry in
                    reply.frame(width: geometry.size.width, height: geometry.size.height, alignment: .topLeading)
                }
            }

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

    private static let cache: NSCache<NSString, PreparedContent> = {
        let cache = NSCache<NSString, PreparedContent>()
        cache.countLimit = 128
        cache.totalCostLimit = 2 * 1024 * 1024
        return cache
    }()

    private final class PreparedContent {
        let mentionFormatting: ChatMentionFormatting?
        let fallback: AttributedString?
        let markdown: MarkdownContent
        let codeBlocks: [(language: String?, code: String)]
        // A reply can be shown at different widths in the transcript and the task sidebar.
        var heights: [(width: CGFloat, height: CGFloat)] = []

        init(mentionFormatting: ChatMentionFormatting?, fallback: AttributedString? = nil, blocks: [MarkdownBlock] = []) {
            self.mentionFormatting = mentionFormatting
            self.fallback = fallback
            markdown = MarkdownContent(blocks: blocks)
            codeBlocks = blocks.flatMap(\.codeBlocks)
        }
    }

    // MarkdownSelectableText resizes its NSTextView during measurement. Keep the measuring view
    // out of placement so speculative widths never rewrap the visible reply. The GeometryReader
    // gives the visible renderer only the bounds SwiftUI has allocated to the row.
    private struct ReplyLayout: Layout {
        let content: PreparedContent

        func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
            let measurement = subviews[0]
            guard let width = proposal.width, width.isFinite, width > 0 else {
                return measurement.sizeThatFits(proposal)
            }
            if let cached = content.heights.first(where: { $0.width == width }) {
                return CGSize(width: width, height: cached.height)
            }
            let size = measurement.sizeThatFits(ProposedViewSize(width: width, height: nil))
            if content.heights.count == 4 { content.heights.removeFirst() }
            content.heights.append((width, size.height))
            return size
        }

        func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
            subviews[1].place(at: bounds.origin, anchor: .topLeading,
                              proposal: ProposedViewSize(width: bounds.width, height: bounds.height))
        }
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

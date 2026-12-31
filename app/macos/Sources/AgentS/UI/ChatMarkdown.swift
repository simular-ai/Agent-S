import AgentSCore
import AppKit
import struct Markdown.Document
import struct Markdown.HTMLBlock
import struct Markdown.InlineHTML
import protocol Markdown.Markup
import SwiftMarkdownView
import SwiftUI

struct ChatMentionFormatting: Equatable, Sendable {
    let members: [TaskChatMember]
    let reservedHandles: Set<String>

    func ranges(in text: String) -> [Range<String.Index>] {
        TaskChatRouting.mentionRanges(in: text, members: members, reservedHandles: reservedHandles)
    }
}

struct ChatMarkdown: View, Equatable {
    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.markdown == rhs.markdown && lhs.mentionFormatting == rhs.mentionFormatting
            && lhs.latestBlockOnly == rhs.latestBlockOnly && lhs.preparesInBackground == rhs.preparesInBackground
    }

    let markdown: String
    var mentionFormatting: ChatMentionFormatting? = nil
    var latestBlockOnly = false
    var preparesInBackground = false
    @State private var previousContent: PreparedContent?

    private struct Source: Equatable, Sendable {
        let markdown: String
        let mentionFormatting: ChatMentionFormatting?
        let latestBlockOnly: Bool

        var cacheKey: NSString { "\(latestBlockOnly):\(markdown)" as NSString }
    }

    private struct Parsed: Sendable {
        let fallback: AttributedString?
        let blocks: [MarkdownBlock]
    }

    var body: some View {
        let source = Source(markdown: markdown, mentionFormatting: mentionFormatting, latestBlockOnly: latestBlockOnly)
        if preparesInBackground {
            let cached = Self.cachedContent(for: source)
            Group {
                if let content = cached ?? previousContent {
                    reply(content)
                } else {
                    Text(verbatim: markdown).textSelection(.enabled)
                }
            }
            .task(id: source) {
                if let cached {
                    previousContent = cached
                    return
                }
                let parsed = await Self.parseInBackground(source)
                guard !Task.isCancelled, let parsed else { return }
                previousContent = Self.cacheContent(parsed, for: source)
            }
        } else {
            reply(Self.cachedContent(for: source) ?? Self.cacheContent(Self.parse(source), for: source))
        }
    }

    @ViewBuilder private func reply(_ content: PreparedContent) -> some View {
        if let fallback = content.fallback {
            Text(fallback).textSelection(.enabled)
        } else {
            formattedReply(content)
        }
    }

    private static func cachedContent(for source: Source) -> PreparedContent? {
        guard let cached = cache.object(forKey: source.cacheKey),
              cached.mentionFormatting == source.mentionFormatting else { return nil }
        return cached
    }

    private static func cacheContent(_ parsed: Parsed, for source: Source) -> PreparedContent {
        let content = PreparedContent(mentionFormatting: source.mentionFormatting,
                                      fallback: parsed.fallback, blocks: parsed.blocks)
        cache.setObject(content, forKey: source.cacheKey, cost: source.markdown.utf8.count)
        return content
    }

    @concurrent
    private static func parseInBackground(_ source: Source) async -> Parsed? {
        guard !Task.isCancelled else { return nil }
        return parse(source)
    }

    private nonisolated static func parse(_ source: Source) -> Parsed {
        // SwiftMarkdownView omits raw HTML nodes, which can include reply text in a block.
        let blocks = containsRawHTML(source.markdown) ? [] : MarkdownContent(parsing: source.markdown).blocks
        if blocks.isEmpty && !source.markdown.isEmpty {
            let text = source.latestBlockOnly ? latestFallbackParagraph(source.markdown) : source.markdown
            return Parsed(fallback: inlineAttributed(text, mentionFormatting: source.mentionFormatting), blocks: [])
        }
        let visibleBlocks = source.latestBlockOnly ? blocks.suffix(1) : blocks[...]
        let formatted = visibleBlocks.map { $0.forChat(mentionRanges: source.mentionFormatting?.ranges(in:)) }
        return Parsed(fallback: nil, blocks: formatted)
    }

    private nonisolated static func latestFallbackParagraph(_ markdown: String) -> String {
        let lines = markdown.trimmingCharacters(in: .whitespacesAndNewlines)
            .split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        let boundary = lines.lastIndex { $0.allSatisfy(\.isWhitespace) }
        let start = boundary.map { lines.index(after: $0) } ?? lines.startIndex
        return lines[start...].joined(separator: "\n")
    }

    /// Inline-only formatting: links, emphasis, code and bolded mentions as styled runs. Quote cards
    /// reuse it because their text has to stay line-clampable, which the block renderer above is not.
    nonisolated static func inlineAttributed(_ source: String,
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
        return VStack(alignment: .leading, spacing: 4) {
            if content.sections.isEmpty {
                replyText(content)
            } else {
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(content.sections.indices, id: \.self) { index in
                        switch content.sections[index] {
                        case let .text(part):
                            replyText(part)
                        case let .table(table):
                            ChatTable(table: table)
                        }
                    }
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

    private func replyText(_ content: PreparedContent) -> some View {
        ReplyLayout(content: content) {
            if content.hasTables {
                TableReplyMeasurement(content: content).hidden()
            } else {
                Self.selectableReply(content.markdown).hidden()
            }
            GeometryReader { geometry in
                Self.selectableReply(content.markdown(fitting: geometry.size.width))
                    .frame(width: geometry.size.width, height: geometry.size.height, alignment: .topLeading)
            }
        }
    }

    private struct ChatTable: View {
        let table: TableData

        var body: some View {
            let rows = [table.headerRow] + table.bodyRows
            let widths = table.chatColumnWidths(theme: ChatMarkdown.theme)
            ScrollView(.horizontal) {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(rows.indices, id: \.self) { row in
                        HStack(alignment: .top, spacing: 0) {
                            ForEach(widths.indices, id: \.self) { column in
                                let cells = rows[row].cells
                                let value = column < cells.count ? cells[column] : []
                                let runs: [MarkdownInline] = row == 0 ? [.strong(value)] : value
                                ChatMarkdown.selectableReply(MarkdownContent(blocks: [.paragraph(runs)]))
                                    .fixedSize(horizontal: false, vertical: true)
                                    .frame(width: widths[column], alignment: .topLeading)
                                    .padding(8)
                            }
                        }
                        .background(Color.primary.opacity(row == 0 ? 0.08 : 0))
                        if row < rows.count - 1 { Divider() }
                    }
                }
                .fixedSize(horizontal: true, vertical: true)
                .padding(.bottom, 8)
            }
            .fixedSize(horizontal: false, vertical: true)
        }
    }

    private static func selectableReply(_ markdown: MarkdownContent) -> some View {
        MarkdownSelectableText(markdown, theme: theme).markdownImagePolicy(.bundleOnly)
    }

    /// SwiftMarkdownView omits raw HTML nodes, which can include reply text in a block.
    private nonisolated static func containsRawHTML(_ source: String) -> Bool {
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
        enum Section {
            case text(PreparedContent)
            case table(TableData)
        }

        private(set) var sections: [Section] = []
        let hasTables: Bool
        private var tableWidths: [CGFloat] = []
        // A reply can be shown at different widths in the transcript and the task sidebar.
        var heights: [(width: CGFloat, height: CGFloat)] = []

        init(mentionFormatting: ChatMentionFormatting?, fallback: AttributedString? = nil, blocks: [MarkdownBlock] = []) {
            self.mentionFormatting = mentionFormatting
            self.fallback = fallback
            markdown = MarkdownContent(blocks: blocks)
            codeBlocks = blocks.flatMap(\.codeBlocks)
            hasTables = blocks.contains(where: \.containsChatTable)

            // Keep adjacent prose selectable together and let only the table scroll.
            guard blocks.contains(where: { if case .table = $0 { return true }; return false }) else { return }
            var prose: [MarkdownBlock] = []
            func flushProse() {
                guard !prose.isEmpty else { return }
                sections.append(.text(PreparedContent(mentionFormatting: mentionFormatting, blocks: prose)))
                prose.removeAll()
            }
            for block in blocks {
                if case let .table(table) = block {
                    flushProse()
                    sections.append(.table(table))
                } else {
                    prose.append(block)
                }
            }
            flushProse()
        }

        func markdown(fitting width: CGFloat) -> MarkdownContent {
            guard hasTables else { return markdown }

            var tableIndex = 0
            let blocks = markdown.blocks.flatMap { block in
                block.replacingChatTables { table, indent in
                    let index = tableIndex
                    tableIndex += 1
                    if index == tableWidths.count {
                        tableWidths.append(table.minimumChatWidth(theme: ChatMarkdown.theme)
                            + CGFloat(indent) * ChatMarkdown.theme.indentStep)
                    }
                    return width >= tableWidths[index] ? [.table(table)] : table.stackedChatRows
                }
            }
            return MarkdownContent(blocks: blocks)
        }
    }

    // Measure the representation for each proposed width while keeping the visible text view
    // on the actual width assigned by ReplyLayout.
    private struct TableReplyMeasurement: NSViewRepresentable {
        let content: PreparedContent

        struct Reply: View {
            let markdown: MarkdownContent
            let width: CGFloat?

            var body: some View {
                ChatMarkdown.selectableReply(markdown).frame(width: width, alignment: .topLeading)
            }
        }

        func makeNSView(context: Context) -> NSHostingView<Reply> {
            NSHostingView(rootView: Reply(markdown: content.markdown(fitting: 0), width: nil))
        }

        func updateNSView(_ view: NSHostingView<Reply>, context: Context) {
            view.rootView = Reply(markdown: content.markdown(fitting: 0), width: nil)
        }

        func sizeThatFits(_ proposal: ProposedViewSize, nsView: NSHostingView<Reply>, context: Context) -> CGSize? {
            guard let width = proposal.width, width.isFinite, width > 0 else { return nil }
            nsView.rootView = Reply(markdown: content.markdown(fitting: width), width: width)
            return nsView.fittingSize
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
            if content.heights.count >= 24 { content.heights.removeFirst() }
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

    var containsChatTable: Bool {
        switch self {
        case .table:
            return true
        case let .aside(_, blocks):
            return blocks.contains(where: \.containsChatTable)
        case let .unorderedList(items), let .orderedList(_, items):
            return items.contains { $0.blocks.contains(where: \.containsChatTable) }
        default:
            return false
        }
    }

    func replacingChatTables(indent: Int = 0, _ replace: (TableData, Int) -> [Self]) -> [Self] {
        func replaceInItems(_ items: [ListItem]) -> [ListItem] {
            items.map { item in
                ListItem(blocks: item.blocks.flatMap { $0.replacingChatTables(indent: indent + 1, replace) },
                         isChecked: item.isChecked)
            }
        }

        switch self {
        case let .table(table):
            return replace(table, indent)
        case let .aside(kind, blocks):
            return [.aside(kind: kind, content: blocks.flatMap { $0.replacingChatTables(indent: indent + 1, replace) })]
        case let .unorderedList(items):
            return [.unorderedList(replaceInItems(items))]
        case let .orderedList(start, items):
            return [.orderedList(start: start, items: replaceInItems(items))]
        default:
            return [self]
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

private extension TableData {
    func chatColumnWidths(theme: MarkdownTextTheme) -> [CGFloat] {
        let rows = [headerRow] + bodyRows
        var widths = Array(repeating: CGFloat(48), count: rows.map(\.cells.count).max() ?? 0)
        for (index, row) in rows.enumerated() {
            let font = theme.bodyFont(bold: index == 0)
            for (column, cell) in row.cells.enumerated() {
                let rendered = NSMutableAttributedString()
                for inline in cell {
                    inline.appendTableMeasurement(to: rendered, font: font, theme: theme)
                }
                widths[column] = max(widths[column], min(240, ceil(rendered.size().width) + 4))
            }
        }
        return widths
    }

    func minimumChatWidth(theme: MarkdownTextTheme) -> CGFloat {
        let rows = [headerRow] + bodyRows
        let columnCount = rows.map(\.cells.count).max() ?? 0
        let padding: CGFloat = 18 // SwiftMarkdownView's gap after each tab-stop column.
        var tabWidths = Array(repeating: CGFloat.zero, count: columnCount)
        var renderedWidths = tabWidths

        for (rowIndex, row) in rows.enumerated() {
            let font = theme.bodyFont(bold: rowIndex == 0)
            for (column, cell) in row.cells.enumerated() {
                let rendered = NSMutableAttributedString()
                for inline in cell {
                    inline.appendTableMeasurement(to: rendered, font: font, theme: theme)
                }
                // A literal tab would be interpreted as a column separator by the grid.
                if rendered.string.contains("\t") { return .infinity }
                // The dependency sizes its tab stops with plain text even for styled runs.
                tabWidths[column] = max(tabWidths[column],
                    (rendered.string as NSString).size(withAttributes: [.font: font]).width)
                renderedWidths[column] = max(renderedWidths[column], rendered.size().width)
            }
        }

        // A cell that crosses the next tab stop can skip a column at any viewport width.
        if zip(renderedWidths.dropLast(), tabWidths).contains(where: { $0 > $1 + padding }) {
            return .infinity
        }
        return zip(renderedWidths, tabWidths).reduce(0) { $0 + max($1.0, $1.1) + padding }.rounded(.up)
    }

    var stackedChatRows: [MarkdownBlock] {
        let headers = headerRow.cells
        if bodyRows.isEmpty {
            let labels = headers.filter { !$0.isEmpty }
            return labels.isEmpty ? [] : [.paragraph(labels.enumerated().flatMap { index, label in
                (index == 0 ? [] : [.hardBreak]) + [.strong(label)]
            })]
        }

        return bodyRows.map { row in
            var lines: [MarkdownInline] = []
            for column in 0..<max(headers.count, row.cells.count) {
                let header = column < headers.count ? headers[column] : []
                let value = column < row.cells.count ? row.cells[column] : []
                guard !header.isEmpty || !value.isEmpty else { continue }
                if !lines.isEmpty { lines.append(.hardBreak) }
                if !header.isEmpty {
                    lines.append(.strong(header))
                    if !value.isEmpty { lines.append(.text(": ")) }
                }
                lines += column == 0 ? [.strong(value)] : value
            }
            return .paragraph(lines)
        }
    }
}

private extension MarkdownInline {
    func appendTableMeasurement(to output: NSMutableAttributedString, font: NSFont, theme: MarkdownTextTheme) {
        let text: String
        var renderedFont = font
        switch self {
        case let .text(value):
            text = value
        case let .code(code):
            text = code
            renderedFont = theme.codeFont
        case let .inlineMath(latex):
            text = "$\(latex)$"
            renderedFont = theme.codeFont
        case .softBreak, .hardBreak:
            text = " "
        case let .emphasis(children):
            let italic = NSFontManager.shared.convert(font, toHaveTrait: .italicFontMask)
            for child in children { child.appendTableMeasurement(to: output, font: italic, theme: theme) }
            return
        case let .strong(children):
            let bold = NSFontManager.shared.convert(font, toHaveTrait: .boldFontMask)
            for child in children { child.appendTableMeasurement(to: output, font: bold, theme: theme) }
            return
        case let .strikethrough(children), let .link(_, _, children):
            for child in children { child.appendTableMeasurement(to: output, font: font, theme: theme) }
            return
        case let .image(_, alt, _):
            text = alt
        }
        output.append(NSAttributedString(
            string: text.replacingOccurrences(of: "\n", with: " "),
            attributes: [.font: renderedFont]
        ))
    }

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

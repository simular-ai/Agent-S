import SwiftUI
import AgentSCore

struct ChatTranscriptRow: View {
    let row: ChatTranscript.Row
    let isRunning: Bool
    var showsWorking = false
    var onHandoffDecision: ((UUID, Bool) -> Void)?
    var neutralUserMessages = false
    var isEmailDraftEditable = false
    var preparesMarkdownInBackground = false
    var generatedURL: ((URL) -> URL?)? = nil

    var body: some View {
        switch row.content {
        case let .message(item):
            ChatRow(item: item, onHandoffDecision: onHandoffDecision, neutralUserMessages: neutralUserMessages,
                    isEmailDraftEditable: isEmailDraftEditable,
                    preparesMarkdownInBackground: preparesMarkdownInBackground, generatedURL: generatedURL)
        case let .activity(steps):
            ChatActivityBar(steps: steps, isCurrentTurnRunning: isRunning && row.isCurrentTurn,
                            showsWorking: showsWorking, didCompleteTurn: row.didCompleteTurn)
        }
    }
}

/// One disclosure for an uninterrupted stretch of tool calls.
struct ChatActivityBar: View {
    let steps: ArraySlice<ChatItem>
    let isCurrentTurnRunning: Bool
    let showsWorking: Bool
    var didCompleteTurn = false
    @State private var expanded = false
    @State private var expandedStepID: String?

    var body: some View {
        let status = Summary(steps: steps, isCurrentTurnRunning: isCurrentTurnRunning,
                             showsWorking: showsWorking, didCompleteTurn: didCompleteTurn)
        return VStack(alignment: .leading, spacing: 0) {
            Button { expanded.toggle() } label: {
                HStack(spacing: 8) {
                    statusIcon(status).frame(width: 14, height: 16)
                    Text(status.title).font(.callout.weight(.medium)).lineLimit(1).help(status.title)
                    Spacer(minLength: 0)
                    if let count = status.count {
                        Text(count).font(.caption).foregroundStyle(.secondary).fixedSize()
                    }
                    if let issue = status.issue {
                        Text(issue).font(.caption).foregroundStyle(status.hasFailure ? Color.red : .secondary).fixedSize()
                    }
                    Image(systemName: expanded ? "chevron.down" : "chevron.right")
                        .font(.caption2.weight(.semibold)).foregroundStyle(.tertiary)
                }
                .padding(.horizontal, 12).padding(.vertical, 8)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(status.title)
            .accessibilityValue(status.accessibilityValue)
            .accessibilityHint(expanded ? "Hide activity steps" : "Show activity steps")

            if expanded {
                Divider().padding(.horizontal, 12)
                ChatActivitySteps(steps: steps, isCurrentTurnRunning: isCurrentTurnRunning,
                                  expandedStepSelection: $expandedStepID)
            }
        }
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.hairline).allowsHitTesting(false) }
    }

    struct Summary {
        let title: String
        let count: String?
        let issue: String?
        let isWorking: Bool
        let hasFailure: Bool

        var accessibilityValue: String {
            [count, issue, isWorking ? "Running" : (issue == nil ? "Completed" : nil)]
                .compactMap { $0 }.joined(separator: ", ")
        }

        var symbol: String { hasFailure ? "exclamationmark.circle" : issue == nil ? "checkmark.circle" : "clock" }

        init(steps: ArraySlice<ChatItem>, isCurrentTurnRunning: Bool, showsWorking: Bool, didCompleteTurn: Bool) {
            var active: ChatItem?
            var failureCount = 0
            var unfinished = 0
            for step in steps {
                if case let .step(_, done, failed, _) = step.kind {
                    if failed { failureCount += 1 }
                    else if !done {
                        if isCurrentTurnRunning { active = step }
                        else { unfinished += 1 }
                    }
                }
            }

            let working = active != nil || showsWorking
            let allFailed = failureCount > 0 && failureCount == steps.count
            isWorking = working
            hasFailure = !working && !didCompleteTurn && allFailed
            count = steps.count > 1 ? "\(steps.count) steps" : nil
            if hasFailure { issue = "\(failureCount) failed" }
            else if !working, !didCompleteTurn, unfinished > 0 { issue = "\(unfinished) unfinished" }
            else { issue = nil }

            let step = working ? active ?? steps.last : (steps.count == 1 ? steps.first : nil)
            title = step?.activityStepTitle ?? "Activity"
        }
    }

    @ViewBuilder private func statusIcon(_ status: Summary) -> some View {
        if status.isWorking {
            ProgressView().controlSize(.mini)
        } else {
            let color: Color = status.hasFailure ? .red : .secondary
            Image(systemName: status.symbol).foregroundStyle(color)
        }
    }
}

/// The steps and their expandable details, independent of the activity header.
struct ChatActivitySteps: View {
    private static let listInset: CGFloat = 8
    private static let rowInset: CGFloat = 4
    private static let iconWidth: CGFloat = 14
    private static let rowSpacing: CGFloat = 8
    private static let detailInset: CGFloat = 10
    private static let titleInset = rowInset + iconWidth + rowSpacing

    let steps: ArraySlice<ChatItem>
    let isCurrentTurnRunning: Bool
    /// A caller that hides the list can keep its selection across close and reopen.
    @Binding var expandedStepSelection: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(steps) { step in stepRow(step) }
        }
        .padding(.horizontal, Self.listInset).padding(.vertical, 4)
    }

    @ViewBuilder private func stepRow(_ item: ChatItem) -> some View {
        if case let .step(name, done, failed, output) = item.kind, let title = item.activityStepTitle {
            let open = expandedStepSelection == item.id
            let active = !done && isCurrentTurnRunning
            let status = failed ? "Failed" : done ? "Completed" : active ? "Running" : "Unfinished"
            let label = ToolActivity.toolLabel(name)
            let toolLabel = !label.isEmpty && title.caseInsensitiveCompare(label) != .orderedSame ? label : nil
            let symbol = failed ? "exclamationmark.circle" : done ? "checkmark" : active ? "circle.dotted" : "clock"
            Button { expandedStepSelection = open ? nil : item.id } label: {
                HStack(spacing: Self.rowSpacing) {
                    Image(systemName: symbol).font(.caption).frame(width: Self.iconWidth)
                        .foregroundStyle(failed ? Color.red : .secondary)
                    Text(title).font(.callout).lineLimit(1).layoutPriority(1).help(title)
                    if let toolLabel {
                        Text(toolLabel).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    }
                    Spacer(minLength: 0)
                    if failed || !done {
                        Text(status).font(.caption).foregroundStyle(failed ? Color.red : .secondary).fixedSize()
                    }
                    Image(systemName: open ? "chevron.down" : "chevron.right")
                        .font(.caption2).foregroundStyle(.tertiary)
                }
                .padding(.horizontal, Self.rowInset).padding(.vertical, 5)
                .background(open ? Theme.bubble : .clear, in: RoundedRectangle(cornerRadius: 6))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(title)
            .accessibilityValue(toolLabel.map { "\($0), \(status)" } ?? status)
            .accessibilityHint(open ? "Hide step details" : "Show step details")

            if open {
                let generic = ToolActivity.title(tool: name, summary: item.text, detail: item.toolInput)
                let input = item.toolInput ?? (item.text == name || item.text == generic ? "" : item.text)
                let details = VStack(alignment: .leading, spacing: 8) {
                    stepDetail("Tool", name)
                    stepDetail("Input", input)
                    stepDetail("Output", output)
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                ViewThatFits(in: .vertical) {
                    details
                    ScrollView { details }
                }
                .frame(maxHeight: 180)
                .padding(Self.detailInset)
                .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 8))
                .padding(.leading, Self.titleInset - Self.detailInset).padding(.vertical, 4)
            }
        }
    }

    @ViewBuilder private func stepDetail(_ label: String, _ value: String) -> some View {
        if !value.isEmpty {
            VStack(alignment: .leading, spacing: 3) {
                Text(label).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                Text(verbatim: value).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
            }
        }
    }
}

extension ChatItem {
    var activityStepTitle: String? {
        guard case let .step(name, _, _, _) = kind else { return nil }
        return ToolActivity.activityTitle(tool: name, summary: text, detail: toolInput, description: toolDescription)
    }
}

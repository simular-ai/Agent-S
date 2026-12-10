import AgentSCore
import SwiftUI

struct SlackMessageTimestamp: View {
    let date: Date
    let now: Date
    var channel: String? = nil

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            let timestamp = date.formatted(date: .abbreviated, time: .shortened)
            Text(verbatim: channel.map { "\($0) · \(timestamp)" } ?? timestamp)
                .accessibilityLabel(Text("Sent \(timestamp)" + (channel.map { " in \($0)" } ?? "")))
            if now >= ActionItem.outdatedAt(date) {
                Text("Outdated")
                    .font(.caption2.weight(.medium))
                    .fixedSize()
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(.quaternary, in: Capsule())
                    .help("This message was sent at least seven days ago.")
            }
        }
        .font(.caption)
        .foregroundStyle(.secondary)
    }
}

struct ActionItemPriorityBadge: View {
    let priority: ActionItem.Priority

    private var label: String {
        switch priority {
        case .high: "High"
        case .medium: "Medium"
        case .low: "Low"
        }
    }

    private var color: Color {
        switch priority {
        case .high: .red
        case .medium: .orange
        case .low: .secondary
        }
    }

    var body: some View {
        Text(label)
            .font(.caption2.weight(.semibold))
            .foregroundStyle(color)
            .fixedSize()
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(color.opacity(0.12), in: Capsule())
            .accessibilityLabel(Text("\(label) priority"))
            .help("\(label) priority")
    }
}

/// Refresh the badges and ordering together when any message reaches the age cutoff.
struct ActionItemAgeTimeline<Content: View>: View {
    let items: [ActionItem]
    @ViewBuilder let content: (Date) -> Content

    var body: some View {
        let now = Date.now
        let upcoming = Set(items.flatMap { $0.sources.compactMap(\.slackMessageDate) }
            .map(ActionItem.outdatedAt).filter { $0 > now })
        TimelineView(.explicit([now] + upcoming.sorted())) { _ in
            content(.now)
        }
    }
}

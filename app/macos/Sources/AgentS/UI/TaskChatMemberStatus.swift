import AgentSCore
import SwiftUI

/// A member's setup health, drawn the way a character sheet shows it: a state label and a bar of the
/// runs that finished. The assignment panel reads the same record the picker does, so the user can
/// see why the group skipped a member instead of guessing.
struct TaskChatMemberStatus: View {
    let health: TaskChatHealth.Status
    var now: Date = Date()
    /// The member row keeps one line per agent, so the bar lives in the profile popover.
    var showsBar = true

    var body: some View {
        HStack(spacing: 6) {
            if showsBar {
                TaskChatHealthBar(health: health)
            }
            TaskChatStatePill(state: health.state, text: stateText)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text("Setup status"))
        .accessibilityValue(Text(verbatim: accessibilityValue))
        .help(Text(verbatim: helpText))
    }

    private var stateText: String {
        switch health.state {
        case .ready: return "Ready"
        case .untested: return "Untested"
        case .coolingDown: return "Cooling down · \(cooldownMinutes) min"
        }
    }

    private var cooldownMinutes: Int {
        max(1, Int((health.remainingCooldown(at: now) / 60).rounded(.up)))
    }

    private var accessibilityValue: String {
        "\(stateText), \(health.summary)"
    }

    private var helpText: String {
        var lines = [stateText, health.summary]
        if let failure = health.lastFailure { lines.append("Last stop: \(failure.label)") }
        return lines.joined(separator: " · ")
    }
}

/// The state as a small capsule, with the mark that matches it.
struct TaskChatStatePill: View {
    let state: TaskChatHealth.Status.State
    let text: String

    var body: some View {
        HStack(spacing: 3) {
            Image(systemName: symbol).font(.system(size: 9, weight: .bold))
            Text(verbatim: text).font(.caption2.weight(.medium)).lineLimit(1)
        }
        .foregroundStyle(tint)
        .padding(.horizontal, 6).padding(.vertical, 2)
        .background(tint.opacity(0.12), in: Capsule())
        .overlay { Capsule().strokeBorder(tint.opacity(0.25)).allowsHitTesting(false) }
        .fixedSize()
    }

    private var symbol: String {
        switch state {
        case .ready: "bolt.fill"
        case .coolingDown: "hourglass"
        case .untested: "questionmark"
        }
    }

    private var tint: Color {
        switch state {
        case .ready: .green
        case .coolingDown: .orange
        case .untested: .secondary
        }
    }
}

/// Five blocks filled by the share of runs that finished, like a short health bar. An untested setup
/// shows empty blocks rather than a full bar, because nothing has been proven yet.
struct TaskChatHealthBar: View {
    let health: TaskChatHealth.Status

    private static let blocks = 5

    var body: some View {
        HStack(spacing: 2) {
            ForEach(0..<Self.blocks, id: \.self) { index in
                RoundedRectangle(cornerRadius: 1.5)
                    .fill(index < filled ? tint : Color.primary.opacity(0.12))
                    .frame(width: 5, height: 9)
            }
        }
        .accessibilityHidden(true)
    }

    private var filled: Int {
        health.runs == 0 ? 0 : Int((health.rating * Double(Self.blocks)).rounded())
    }

    private var tint: Color {
        health.rating >= 0.8 ? .green : health.rating >= 0.5 ? .orange : .red
    }
}

/// The full record, for the profile popover: how the member's setup has been doing and, when it is
/// waiting, how long is left.
struct TaskChatMemberStatusCard: View {
    let health: TaskChatHealth.Status
    var now: Date = Date()

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text("Setup status").font(.subheadline.weight(.semibold))
                Spacer(minLength: 0)
                TaskChatStatePill(state: health.state, text: stateText)
            }
            TaskChatHealthBar(health: health)
                .scaleEffect(x: 1, y: 1.6, anchor: .leading)
                .frame(height: 14)
            Text(verbatim: health.summary).font(.caption).foregroundStyle(.secondary)
            if let failure = health.lastFailure {
                Text(verbatim: "Last stop: \(failure.label)")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text(verbatim: explanation)
                .font(.caption).foregroundStyle(.tertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Theme.sidebar, in: RoundedRectangle(cornerRadius: 10))
        .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(Theme.hairline).allowsHitTesting(false) }
    }

    private var stateText: String {
        switch health.state {
        case .ready: return "Ready"
        case .untested: return "Untested"
        case .coolingDown: return "Cooling down · \(cooldownMinutes) min"
        }
    }

    private var cooldownMinutes: Int {
        max(1, Int((health.remainingCooldown(at: now) / 60).rounded(.up)))
    }

    private var explanation: String {
        switch health.state {
        case .untested:
            "No runs in this group yet. Assignment has nothing to go on but the profile."
        case .coolingDown:
            "This setup stopped recently, so the group asks someone else while it waits. It comes back on its own."
        case .ready:
            "The group prefers this member for work it fits while its setup is healthy."
        }
    }
}

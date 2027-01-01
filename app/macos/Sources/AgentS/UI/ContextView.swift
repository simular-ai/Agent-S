import SwiftUI
import AgentSCore

/// The selected agent's memory and session details, below the computer screen.
struct ContextView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var agent: AgentSession
    @State private var showSessionDetails = false
    @State private var showInstructions = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                AgentMemoryView()
                Divider()
                VStack(alignment: .leading, spacing: 10) {
                    DisclosureGroup("Session and instructions", isExpanded: $showSessionDetails) {
                        sessionDetails.padding(.top, 10)
                    }
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    subscriptionUsage
                }
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var subscriptionUsage: some View {
        let routes = Set([ModelProvider.codexAccount, .claudeAccount]
            .compactMap { subscriptionRoute(for: $0) }
            .filter { model.canRefreshWeeklyLimit(for: $0) })
        return section("Weekly subscription usage") {
            subscriptionRow("Codex", provider: .codexAccount)
            subscriptionRow("Claude Code", provider: .claudeAccount)
        }
        .task(id: routes) {
            // One reading when the sidebar appears; later readings come from the turns themselves.
            await model.refreshWeeklyLimits(for: routes)
        }
    }

    private func subscriptionRoute(for provider: ModelProvider) -> AppModel.AccountRoute? {
        let config = agent.config
        guard config.usesLocalComputer || config.privacy == .thisMac else { return nil }
        return AppModel.AccountRoute(provider: provider, inSandbox: config.usesLocalComputer)
    }

    @ViewBuilder
    private func subscriptionRow(_ label: String, provider: ModelProvider) -> some View {
        let emptyReading = provider == .claudeAccount ? "No current usage reading" : "Waiting for usage"
        if let route = subscriptionRoute(for: provider) {
            if let limit = model.weeklyLimit(for: route) {
                TimelineView(.explicit([.distantPast, limit.resetsAt])) { context in
                    if context.date < limit.resetsAt {
                        row(label, "\(limit.remainingPercent)% left")
                            .help("Resets \(limit.resetsAt.formatted(date: .abbreviated, time: .shortened))")
                    } else {
                        row(label, emptyReading)
                    }
                }
            } else {
                row(label, route.inSandbox && !model.accountComputerReady ? "Sandbox unavailable" : emptyReading)
            }
        } else {
            row(label, "Unavailable")
        }
    }

    private var sessionDetails: some View {
        VStack(alignment: .leading, spacing: 12) {
            section("Session") {
                row("Harness", model.harness.displayName)
                row("Model", model.harness == .sai
                    ? "\(model.activeModel) · Sai API" : "\(model.activeModel) · \(model.provider.displayName)")
                if model.harness == .sai { row("Computer", model.saiMachineName) }
                if model.computer == .box { row("Computer", model.boxName.isEmpty ? "Simular Box (default)" : "Simular Box · \(model.boxName)") }
                row("Session", agent.currentSessionID(for: model.memoryRoute(for: agent)) ?? "New (starts with the next message)", mono: true)
                if let usage = agent.lastUsage {
                    row("Last turn", "\(usage.input.formatted()) tokens in · \(usage.output.formatted()) out")
                }
                if let spend = agent.openRouterSpendUSD {
                    row("OpenRouter spend", OpenRouter.formattedSpend(spend))
                } else if agent.config.harness != .sai, agent.config.provider == .openRouter {
                    row("OpenRouter spend", "No usage recorded yet")
                }
            }

            section("Instructions") {
                DisclosureGroup(isExpanded: $showInstructions) {
                    Text(instructions)
                        .font(.system(.caption, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.top, 6)
                } label: {
                    Text(instructionsLabel)
                        .font(.callout).foregroundStyle(.secondary)
                }
            }
        }
        .foregroundStyle(.primary)
    }

    private var instructions: String {
        if model.computer == .box {
            switch model.harness {
            case .claudeCode: return Box.instructions(boxName: model.boxName)
            case .deepSeek: return DeepSeekTurn.instructions(boxName: model.boxName)
            default: return Box.agentInstructions(boxName: model.boxName)
            }
        }
        if model.privacy == .thisMac, model.harness == .deepSeek { return DeepSeekTurn.macInstructions() }
        if model.provider == .codexAccount {
            return CodexAccountTurn.instructions
        }
        if model.privacy == .thisMac, model.harness == .claudeCode {
            return MacAgent.instructions(macToolPath: MacAccess.macTool)
        }
        return AgentInstructions.text(for: model.harness)
    }

    private var instructionsLabel: String {
        if model.computer == .box { return "Simular Box tools" }
        if model.provider == .codexAccount || model.privacy == .thisMac && model.harness == .deepSeek {
            return "Agent S tools and approvals"
        }
        if model.harness == .codex || model.harness == .deepSeek { return "Harness instructions" }
        return "System prompt (replaces Claude Code's default)"
    }

    private func section<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title.uppercased()).font(.caption2.weight(.semibold)).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 6, content: content)
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 12).fill(Theme.card))
                .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.hairline))
        }
    }

    private func row(_ label: String, _ value: String, mono: Bool = false) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(label).font(.callout).foregroundStyle(.secondary).frame(width: 80, alignment: .leading)
            Text(value)
                .font(mono ? .system(.callout, design: .monospaced) : .callout)
                .textSelection(.enabled)
                .lineLimit(2)
        }
    }
}

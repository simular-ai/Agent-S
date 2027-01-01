import SwiftUI
import AgentSCore
import Virtualization

/// What the group's computer panel shows: the members' computers, or the local sandbox's files when
/// a member works there. A single agent's computer panel offers the same Screen and Files choice.
enum TaskComputerPanelMode: String, CaseIterable, Identifiable {
    case computers
    case files

    var id: String { rawValue }

    var title: String {
        switch self {
        case .computers: return "Computers"
        case .files: return "Files"
        }
    }

    /// Files belong to the sandbox, so a group without one only has computers to show.
    static func modes(includingSandbox: Bool) -> [Self] {
        includingSandbox ? allCases : [.computers]
    }
}

/// Screens and takeover controls for the computers a group's members use.
struct TaskComputerPanel: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var taskChats: TaskChats
    let room: TaskChatRoom
    @Binding var expandedComputer: TaskComputerID?
    @State private var mode: TaskComputerPanelMode = .computers

    var body: some View {
        let computers = room.computers
        let sandbox = computers.first { $0.id == .sandbox }
        let selected = computers.first { $0.id == expandedComputer }
        let activeMemberIDs = Set(taskChats.activeRuns(for: room.id).map(\.member.id))
        VStack(spacing: 0) {
            if selected != nil {
                expandedHeader
                Divider()
            } else if !computers.isEmpty {
                listHeader(sandbox: sandbox)
                Divider()
            }
            if let error = model.groupComputerControlError(in: room.id) {
                Text(verbatim: error)
                    .font(.callout).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading).padding(12)
            }
            if computers.isEmpty {
                ContentUnavailableView("No group computers", systemImage: "display",
                                       description: Text("Use the members button to add agents and see their computers here."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if mode == .files, sandbox != nil {
                FilesPanel()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                previews(selected.map { [$0] } ?? computers, isExpanded: selected != nil, activeMemberIDs: activeMemberIDs)
            }
        }
        .background(Theme.sidebar)
        .onChange(of: computers.map(\.id)) { _, ids in
            if let expandedComputer, !ids.contains(expandedComputer) { self.expandedComputer = nil }
            // The files belong to the sandbox: going away from it returns to the computers.
            if mode == .files, !ids.contains(.sandbox) { mode = .computers }
        }
    }

    /// The panel's title, with the Files option when a member works in the local sandbox.
    private func listHeader(sandbox: TaskComputer?) -> some View {
        HStack(spacing: 8) {
            Label("Group computers", systemImage: "display")
                .font(.headline)
                .lineLimit(1)
            Spacer(minLength: 4)
            if sandbox != nil {
                Picker("Show", selection: $mode) {
                    ForEach(TaskComputerPanelMode.modes(includingSandbox: sandbox != nil), id: \.self) { mode in
                        Text(mode.title).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 150)
                .accessibilityLabel("Show the group’s computers or the sandbox’s files")
                .help("Watch the group’s computers, or browse the sandbox’s files")
            }
        }
        .padding(.horizontal, 12)
        .frame(height: Theme.titleBarHeight)
    }

    private var expandedHeader: some View {
        HStack(spacing: 8) {
            Label("Group computers", systemImage: "display").font(.headline)
            WindowHeaderSpace(minWidth: 8)
            CircleButton(systemImage: "arrow.down.right.and.arrow.up.left", help: "Back to group computers") {
                expandedComputer = nil
            }
            .accessibilityLabel("Back to group computers")
            .keyboardShortcut(.cancelAction)
        }
        .padding(.horizontal, 16)
        .padding(.leading, 64)
        .frame(height: Theme.titleBarHeight)
    }

    private func previews(_ computers: [TaskComputer], isExpanded: Bool, activeMemberIDs: Set<UUID>) -> some View {
        GeometryReader { viewport in
            ScrollViewReader { proxy in
                // Keep the selected card in the same list so its live connection survives resizing.
                ScrollView {
                    LazyVStack(spacing: 12) {
                        ForEach(computers) { computer in
                            TaskComputerCard(computer: computer,
                                             roomID: room.id,
                                             hasActiveGroupMember: computer.members.contains { activeMemberIDs.contains($0.id) },
                                             expandedHeight: isExpanded ? max(0, viewport.size.height - 24) : nil,
                                             expand: { expandedComputer = computer.id })
                        }
                    }
                    .padding(12)
                }
                .scrollDisabled(isExpanded)
                .onChange(of: expandedComputer) { previous, expanded in
                    guard let target = expanded ?? previous, computers.contains(where: { $0.id == target }) else { return }
                    proxy.scrollTo(target, anchor: expanded == nil ? .center : .top)
                }
            }
        }
    }
}

private struct TaskComputerCard: View {
    @EnvironmentObject private var model: AppModel
    @State private var remoteScreenReady = false
    let computer: TaskComputer
    let roomID: UUID
    let hasActiveGroupMember: Bool
    let expandedHeight: CGFloat?
    let expand: () -> Void

    private var isExpanded: Bool { expandedHeight != nil }
    private var takesOver: Bool { model.hasGroupComputerControl(computer.id, in: roomID) }
    private var isWaitingForControl: Bool { model.isWaitingForGroupComputerControl(computer.id, in: roomID) }
    private var isRunning: Bool { hasActiveGroupMember || model.hasActiveComputerTurn(computer.id) }

    var body: some View {
        let canTakeOver = (computer.location != .cloud || remoteScreenReady)
            && model.canTakeOverGroupComputer(computer, in: roomID)
        return VStack(alignment: .leading, spacing: 9) {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: computer.location.symbol)
                    .font(.callout).foregroundStyle(.secondary)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text(verbatim: computerName).font(.callout.weight(.semibold)).lineLimit(1)
                    if let endpointName {
                        Text(verbatim: endpointName).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    }
                    memberLine
                }
                Spacer(minLength: 0)
                if !isExpanded {
                    CircleButton(systemImage: "arrow.up.left.and.arrow.down.right", help: "Maximize \(computerName)", action: expand)
                        .accessibilityLabel("Maximize \(computerName)")
                }
            }
            if takesOver || isWaitingForControl || canTakeOver || isRunning {
                takeoverControls(canTakeOver: canTakeOver)
            }
            screen
                .frame(maxWidth: .infinity, maxHeight: isExpanded ? .infinity : nil)
                .frame(height: isExpanded ? nil : 205)
                .background(Theme.bubble, in: RoundedRectangle(cornerRadius: 9))
                .clipShape(RoundedRectangle(cornerRadius: 9))
        }
        .padding(10)
        .frame(height: expandedHeight)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.hairline).allowsHitTesting(false) }
    }

    private func takeoverControls(canTakeOver: Bool) -> some View {
        let status = takeoverStatus
        let title = takesOver ? "Release control" : isWaitingForControl ? "Cancel takeover" : "Take over"
        return HStack(spacing: 8) {
            Label(status.title, systemImage: status.symbol)
                .font(.caption).foregroundStyle(takesOver ? Color.primary : .secondary)
            Spacer(minLength: 0)
            Button(title) {
                model.setGroupComputerControl(computer, in: roomID, enabled: !takesOver && !isWaitingForControl)
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .fixedSize()
            .disabled(!canTakeOver && !takesOver && !isWaitingForControl)
            .help(takeoverHelp(canTakeOver: canTakeOver))
            .accessibilityLabel("\(title) · \(computerName)")
        }
    }

    private var takeoverStatus: (title: String, symbol: String) {
        if takesOver, computer.location == .cloud, !remoteScreenReady { return ("Waiting for screen", "hourglass") }
        if takesOver { return (computer.id == .thisMac ? "Use this Mac directly" : "You have control", "hand.raised.fill") }
        if isWaitingForControl { return ("Taking over…", "hourglass") }
        if isRunning { return ("Agent working", "circle.fill") }
        return ("Watching", "eye")
    }

    private func takeoverHelp(canTakeOver: Bool) -> String {
        if takesOver { return "Release screen control so agents can use this computer." }
        if isWaitingForControl { return "Cancel the pending request to take over this computer." }
        if !canTakeOver {
            return isRunning ? "Wait for the agent’s work to finish." : "Wait for the screen to connect."
        }
        if computer.id == .thisMac { return "Use your Mac directly while agent screen actions wait." }
        if computer.id == .sandbox { return "Use your keyboard and mouse after the current desktop command finishes." }
        return "Use your keyboard and mouse on this computer."
    }

    private var computerName: String { model.computerDisplayName(for: computer.id) }

    private var endpointName: String? {
        computer.config.endpoint.flatMap { URL(string: $0)?.host }
    }

    private var memberLine: some View {
        let names = computer.members.map(\.name).joined(separator: ", ")
        return HStack(spacing: 5) {
            HStack(spacing: -4) {
                ForEach(computer.members.prefix(3)) { member in
                    avatar(for: member)
                        .overlay { Circle().strokeBorder(Theme.card, lineWidth: 1) }
                }
            }
            .accessibilityHidden(true)
            Text(verbatim: names)
                .font(.caption).foregroundStyle(.secondary).lineLimit(2)
                .help(names)
        }
    }

    private func avatar(for member: TaskChatMember) -> AgentAvatar {
        if let session = model.agents.first(where: { $0.id == member.id }) {
            return AgentAvatar(config: session.config, size: 17)
        }
        return AgentAvatar(name: member.name, avatarImage: nil, avatarColor: nil, size: 17)
    }

    @ViewBuilder private var screen: some View {
        switch computer.id {
        case .sandbox: sandboxScreen
        case .thisMac: TaskMacScreen()
        case .sai:
            TaskSaiScreen(config: computer.config, isRunning: isRunning, takesOver: takesOver) { remoteScreenReady = $0 }
        case .box:
            TaskBoxScreen(config: computer.config, isRunning: isRunning, takesOver: takesOver, roomID: roomID) {
                remoteScreenReady = $0
            }
        }
    }

    @ViewBuilder private var sandboxScreen: some View {
        if model.isSavingSandbox {
            ProgressView("Saving sandbox…").controlSize(.small)
        } else {
            switch model.phase {
            case .preparing, .booting, .stopping:
                ProgressView(model.status.label).controlSize(.small)
            case .ready:
                if let machine = model.vm.machine {
                    VMDisplay(machine: machine, takeOver: takesOver)
                        .aspectRatio(VMDisplay.aspectRatio(for: machine), contentMode: .fit)
                        .allowsHitTesting(takesOver)
                        .accessibilityLabel("Sandbox screen")
                } else {
                    sandboxStatus("Sandbox screen unavailable", icon: "display")
                }
            case .needsSetup:
                sandboxStatus("Sandbox needs setup", icon: "display")
            case .stopped:
                sandboxStatus(model.hasSavedSandbox ? "Sandbox saved" : "Sandbox is off", icon: "pause.circle")
            case .failed:
                sandboxStatus(model.status.label, icon: "exclamationmark.circle")
            }
        }
    }

    private func sandboxStatus(_ message: String, icon: String) -> some View {
        Label(message, systemImage: icon)
            .font(.callout).foregroundStyle(.secondary).lineLimit(3)
            .multilineTextAlignment(.center)
            .padding(12)
    }
}

import AppKit
import Combine
import SwiftUI

/// Keeps local UI activity visible independently of the main window and its selected conversation.
@MainActor
final class MacTurnPanelController: NSObject, NSWindowDelegate {
    enum Presentation {
        case manual
        case macUI(needsApproval: Bool)
    }

    struct Entry: Identifiable {
        let session: AgentSession
        let groupName: String?
        let open: () -> Void
        let send: (String, @escaping (AgentSession.TaskSteeringResult) -> Void) -> Bool
        let stop: () -> Void

        var id: UUID { session.id }

        @MainActor var title: String {
            guard let groupName else { return session.config.name }
            return "\(session.config.name) · \(groupName)"
        }
    }

    private let state = MacTurnPanelState()
    private var approvalObservations: [UUID: AnyCancellable] = [:]
    private var turnObservations: [UUID: AnyCancellable] = [:]
    private var manualSessionID: UUID?
    private var panel: NSPanel?
    private var restoresChatOnCompletion = true

    func show(_ entry: Entry, presentation: Presentation) {
        let session = entry.session
        let id = session.id
        switch presentation {
        case .manual:
            if let previous = manualSessionID, previous != id { clearManualSession() }
            manualSessionID = id
        case let .macUI(needsApproval):
            guard session.isRunning else { return }
            if turnObservations[id] == nil {
                turnObservations[id] = session.$isRunning.dropFirst().sink { [weak self, weak session] isRunning in
                    guard !isRunning, let self, let session else { return }
                    self.turnObservations[id] = nil
                    guard self.manualSessionID != id else { return }
                    guard let entry = self.state.entries.first(where: { $0.id == id }) else { return }
                    let isGroup = entry.groupName != nil
                    let hasDraft = self.state.drafts[id]?.isEmpty == false
                    let isSelected = self.state.selectedID == id
                    let keepsDraft = hasDraft && (isSelected || isGroup)
                    if keepsDraft || (isSelected && self.state.isKey && !isGroup) {
                        if isSelected { self.manualSessionID = id }
                        return
                    }
                    let wasVisible = self.panel?.isVisible == true
                    self.remove(session, discardDraft: isGroup)
                    if self.restoresChatOnCompletion, wasVisible, self.state.entries.isEmpty {
                        entry.open()
                    }
                }
            } else if !needsApproval {
                return
            }
        }

        if let index = state.entries.firstIndex(where: { $0.id == id }) {
            state.entries[index] = entry
        } else {
            state.entries.append(entry)
        }
        if approvalObservations[id] == nil {
            state.approvals[id] = Set(session.pendingMacApprovals.map(\.id))
            approvalObservations[id] = session.$items.dropFirst().sink { [weak self, weak session] items in
                guard let self, let session else { return }
                let approvals = Set(session.pendingMacApprovals(in: items).map(\.id))
                if self.state.approvals[id] != approvals { self.state.approvals[id] = approvals }
            }
        }
        // A different agent may ask for approval while the person is typing in this panel.
        if state.selectedID == nil || !state.isKey || manualSessionID == id { state.selectedID = id }
        reveal()
    }

    func remove(_ session: AgentSession, discardDraft: Bool = true) {
        let id = session.id
        session.setMacComposerEditing(false)
        approvalObservations[id] = nil
        turnObservations[id] = nil
        if manualSessionID == id { manualSessionID = nil }
        state.entries.removeAll { $0.id == id }
        state.approvals[id] = nil
        state.sendErrors[id] = nil
        if discardDraft { state.drafts[id] = nil }
        if state.selectedID == id { state.selectedID = state.entries.last?.id }
        if state.entries.isEmpty { panel?.orderOut(nil) }
    }

    func windowWillClose(_ notification: Notification) {
        releaseTypingHold()
        for entry in state.entries where entry.groupName != nil && entry.session.macTakeover {
            entry.session.setMacTakeover(false)
        }
        clearManualSession()
    }

    func windowDidBecomeKey(_ notification: Notification) { state.isKey = true }

    func windowDidResignKey(_ notification: Notification) { releaseTypingHold() }

    private func releaseTypingHold() {
        state.isKey = false
        for entry in state.entries { entry.session.setMacComposerEditing(false) }
    }

    func draft(for session: AgentSession) -> String? { state.drafts[session.id] }

    func clearDraft(for session: AgentSession) { state.drafts[session.id] = nil }

    func suppressAutomaticChatRestoration() {
        restoresChatOnCompletion = false
    }

    private func clearManualSession() {
        guard let id = manualSessionID else { return }
        manualSessionID = nil
        if turnObservations[id] == nil, let entry = state.entries.first(where: { $0.id == id }) {
            remove(entry.session, discardDraft: entry.groupName != nil)
        }
    }

    private func reveal() {
        if panel == nil { panel = makePanel() }
        panel?.orderFrontRegardless()
    }

    private func makePanel() -> NSPanel {
        let panel = MacTurnWindow(contentRect: NSRect(x: 0, y: 0, width: 388, height: 354),
                                  styleMask: [.titled, .closable, .resizable, .nonactivatingPanel],
                                  backing: .buffered, defer: false)
        panel.title = "Agent Activity"
        panel.titleVisibility = .hidden
        panel.titlebarAppearsTransparent = true
        panel.delegate = self
        panel.contentMinSize = NSSize(width: 354, height: 240)
        panel.isReleasedWhenClosed = false
        panel.isFloatingPanel = true
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .canJoinAllApplications, .ignoresCycle]
        panel.contentView = MacTurnHostingView(rootView: MacTurnPanelContent(state: state))
        let frameName = "This Mac activity panel"
        if !panel.setFrameUsingName(frameName), let screen = NSApp.mainWindow?.screen ?? NSScreen.main {
            let visible = screen.visibleFrame
            panel.setFrameOrigin(NSPoint(x: max(visible.minX, visible.maxX - panel.frame.width - 18),
                                         y: visible.minY + 18))
        }
        panel.setFrameAutosaveName(frameName)
        return panel
    }
}

@MainActor
private final class MacTurnPanelState: ObservableObject {
    @Published var entries: [MacTurnPanelController.Entry] = []
    @Published var selectedID: UUID?
    @Published var approvals: [UUID: Set<String>] = [:]
    @Published var isKey = false
    @Published var drafts: [UUID: String] = [:]
    @Published var sendErrors: [UUID: String] = [:]
}

private struct MacTurnPanelContent: View {
    @ObservedObject var state: MacTurnPanelState

    var body: some View {
        VStack(spacing: 0) {
            if state.entries.count > 1 {
                Picker("Conversation", selection: $state.selectedID) {
                    ForEach(state.entries) { entry in
                        let waiting = !state.approvals[entry.id, default: []].isEmpty
                        Text(waiting ? "\(entry.title) · Approval needed" : entry.title)
                            .tag(Optional(entry.id))
                    }
                }
                .pickerStyle(.menu)
                .controlSize(.small)
                .padding(.horizontal, 12)
                .padding(.top, 8)
            }
            if let entry = state.entries.first(where: { $0.id == state.selectedID }) {
                MacTurnPanelView(agent: entry.session, draft: Binding(
                    get: { state.drafts[entry.id, default: ""] },
                    set: {
                        state.drafts[entry.id] = $0.isEmpty ? nil : $0
                        state.sendErrors[entry.id] = nil
                    }
                ), sendError: Binding(
                    get: { state.sendErrors[entry.id] },
                    set: { state.sendErrors[entry.id] = $0 }
                ), isPanelKey: state.isKey, groupName: entry.groupName, showConversation: entry.open,
                                 onSubmit: entry.send, onStop: entry.stop)
                .id(entry.id)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.canvas)
    }
}

private final class MacTurnWindow: NSPanel {
    // The nonactivating panel accepts keyboard input only when the person focuses it.
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

private final class MacTurnHostingView<Content: View>: NSHostingView<Content> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

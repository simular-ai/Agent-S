import AppKit
import Combine

/// Observes approvals even while the app has no open windows.
@MainActor
final class DockApprovalBadge {
    private var rosterObservation: AnyCancellable?
    private var sessionObservations: [UUID: AnyCancellable] = [:]
    private var counts: [UUID: Int] = [:]

    init(model: AppModel) {
        rosterObservation = model.$agents.combineLatest(model.taskChats.activeRunSessions)
            .sink { [weak self] agents, groupSessions in self?.observe(agents + groupSessions) }
    }

    private func observe(_ sessions: [AgentSession]) {
        let ids = Set(sessions.map(\.id))
        for id in sessionObservations.keys.filter({ !ids.contains($0) }) {
            sessionObservations[id] = nil
            counts[id] = nil
        }

        for session in sessions where sessionObservations[session.id] == nil {
            let id = session.id
            counts[id] = session.pendingApprovalCount
            sessionObservations[id] = session.objectWillChange
                // Read settled state and coalesce streaming updates.
                .receive(on: DispatchQueue.main)
                .throttle(for: .milliseconds(100), scheduler: DispatchQueue.main, latest: true)
                .map { [weak session] in session?.pendingApprovalCount ?? 0 }
                .removeDuplicates()
                .sink { [weak self] count in
                    guard let self, self.counts[id] != nil else { return }
                    self.counts[id] = count
                    self.refreshLabel()
                }
        }
        refreshLabel()
    }

    private func refreshLabel() {
        let total = counts.values.reduce(0, +)
        let label = total > 0 ? String(total) : nil
        if NSApp.dockTile.badgeLabel != label { NSApp.dockTile.badgeLabel = label }
    }
}

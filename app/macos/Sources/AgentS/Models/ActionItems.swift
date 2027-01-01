import AgentSCore
import Combine
import Foundation

@MainActor
final class ActionItems: ObservableObject {
    @Published private(set) var items: [ActionItem] = []
    @Published private(set) var error: String?
    private let file: URL
    private var loaded = true

    init(file: URL) {
        self.file = file
        guard FileManager.default.fileExists(atPath: file.path) else { return }
        do {
            items = try JSONDecoder().decode([ActionItem].self, from: Data(contentsOf: file))
            for index in items.indices where items[index].state == .inProgress {
                items[index].state = .unconfirmed
            }
        } catch {
            loaded = false
            self.error = "Couldn’t load saved action items."
        }
    }

    func contains(_ item: ActionItem) -> Bool {
        if item.sources.count == 1, let path = item.sources.first.flatMap(slackMessagePath) {
            return items.contains { $0.sources.contains { slackMessagePath($0) == path } }
        }
        return items.contains { existing in
            Set(existing.sources.map(\.url)) == Set(item.sources.map(\.url))
                && existing.title == item.title
        }
    }

    @discardableResult
    func add(_ item: ActionItem) -> Bool {
        guard !contains(item) else { return true }
        return save([item] + items)
    }

    func reconcileSlack(_ attention: SlackInbox.Attention, as identity: SlackIdentity) {
        let updated = items.map { item in
            let paths = slackPaths(for: item, as: identity)
            guard !paths.isEmpty, paths.count == item.sources.count else { return item }
            var item = item
            if paths.allSatisfy(attention.addressedPaths.contains) {
                item.slackAddressed = true
            } else if paths.contains(where: attention.pendingPaths.contains) {
                item.slackAddressed = nil
            }
            return item
        }
        var seen = Set(updated.flatMap { slackPaths(for: $0, as: identity) })
        let additions = attention.suggestions.filter { item in
            guard let path = item.sources.first.flatMap(slackMessagePath) else { return false }
            return seen.insert(path).inserted
        }
        if !additions.isEmpty || updated != items { _ = save(additions + updated) }
    }

    func reconcileGitHub(_ snapshots: [GitHubRepository: [ActionItem]], account: String) -> Int {
        struct Request: Hashable {
            let url: URL
            let kind: ActionItem.GitHubRequest.Kind

            init?(_ item: ActionItem, account: String) {
                guard let request = item.githubRequest, request.account == account,
                      let source = item.sources.first, source.githubRepository != nil else { return nil }
                url = source.url
                kind = request.kind
            }
        }

        var current: [Request: ActionItem] = [:]
        for item in snapshots.values.joined() {
            if let request = Request(item, account: account) { current[request] = item }
        }
        var updated = items.map { item in
            guard let request = Request(item, account: account), !item.isSourceAddressed,
                  let repository = item.sources.first?.githubRepository, snapshots[repository] != nil else { return item }
            var updated = item
            if current.removeValue(forKey: request) == nil { updated.githubRequest?.addressed = true }
            return updated
        }
        let additions = current.values.sorted {
            ($0.newestMessageDate ?? .distantPast, $0.title) > ($1.newestMessageDate ?? .distantPast, $1.title)
        }
        guard !additions.isEmpty || updated != items else { return 0 }
        updated.insert(contentsOf: additions, at: 0)
        return save(updated) ? additions.count : 0
    }

    func dismissedSlackPaths(as identity: SlackIdentity) -> Set<String> {
        Set(items.flatMap { item in
            switch item.state {
            case .dismissed, .sent: return slackPaths(for: item, as: identity)
            default: return []
            }
        })
    }

    private func slackPaths(for item: ActionItem, as identity: SlackIdentity) -> [String] {
        if let thread = item.slackThread,
           thread.user != identity.userID || thread.workspace != identity.teamID { return [] }
        return item.sources.compactMap { source in
            guard let path = slackMessagePath(source) else { return nil }
            let team = URLComponents(url: source.url, resolvingAgainstBaseURL: false)?
                .queryItems?.first { $0.name == "team" }?.value
            return team == nil || team == identity.teamID ? path : nil
        }
    }

    private func slackMessagePath(_ source: ActionItem.Source) -> String? {
        // Workspace permalinks and app.slack.com links can point to the same channel and message.
        source.service == "Slack" ? source.url.path : nil
    }

    @discardableResult
    func update(_ item: ActionItem, from state: ActionItem.State) -> Bool {
        guard let index = items.firstIndex(where: { $0.id == item.id && $0.state == state }),
              item.state != .inProgress || !items[index].isSourceAddressed else { return false }
        var updated = items
        updated[index] = item
        return save(updated)
    }

    func finish(_ item: ActionItem) {
        if !update(item, from: .inProgress),
           let index = items.firstIndex(where: { $0.id == item.id && $0.state == .inProgress }) {
            // Keep the actual outcome in the UI even if storage fails. On restart the
            // on-disk in-progress marker becomes unconfirmed and cannot resend.
            items[index] = item
        }
    }

    private func save(_ updated: [ActionItem]) -> Bool {
        guard loaded else { return false }
        do {
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(),
                                                    withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(updated).write(to: file, options: .atomic)
            items = updated
            error = nil
            return true
        } catch {
            self.error = "Couldn’t save action items."
            return false
        }
    }
}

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

    func addSlackSuggestions(_ suggestions: [ActionItem]) -> Bool {
        var seen = Set(items.flatMap(\.sources).compactMap(slackMessagePath))
        let additions = suggestions.filter { item in
            guard let path = item.sources.first.flatMap(slackMessagePath) else { return false }
            return seen.insert(path).inserted
        }
        return additions.isEmpty || save(additions + items)
    }

    private func slackMessagePath(_ source: ActionItem.Source) -> String? {
        // Workspace permalinks and app.slack.com links can point to the same channel and message.
        source.service == "Slack" ? source.url.path : nil
    }

    @discardableResult
    func update(_ item: ActionItem, from state: ActionItem.State) -> Bool {
        guard let index = items.firstIndex(where: { $0.id == item.id && $0.state == state }) else { return false }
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

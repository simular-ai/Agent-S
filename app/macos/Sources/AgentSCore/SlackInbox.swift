import Foundation

/// What the app keeps from Slack: the channels it follows, each one's cursor, and an
/// append-only transcript. Text only — the token lives in the Keychain, never here.
public actor SlackInbox {
    /// A channel being followed. `lastTS` is the newest message already stored, so the next
    /// `conversations.history` call only asks for what came after it.
    public struct Tracked: Codable, Equatable, Sendable, Identifiable {
        public var id: String
        public var name: String
        public var isPrivate: Bool
        public var lastTS: String?

        public init(id: String, name: String, isPrivate: Bool = false, lastTS: String? = nil) {
            self.id = id
            self.name = name
            self.isPrivate = isPrivate
            self.lastTS = lastTS
        }

        public var label: String { "#\(name)" }
    }

    public struct Summary: Equatable, Sendable {
        public let channels: Int
        public let messages: Int
        public let newest: String?

        public init(channels: Int, messages: Int, newest: String?) {
            self.channels = channels
            self.messages = messages
            self.newest = newest
        }
    }

    private let directory: URL
    private let retention: TimeInterval
    private let cap: Int
    private var trackedChannels: [String: Tracked] = [:]
    private var index: [String: [SlackMessage]] = [:]
    private var seen = Set<String>()
    private var names: [String: String] = [:]
    private var loaded = false

    public init(directory: URL, retention: TimeInterval = 30 * 24 * 60 * 60, cap: Int = 5_000) {
        self.directory = directory
        self.retention = retention
        self.cap = cap
    }

    public nonisolated var transcriptURL: URL { directory.appendingPathComponent("slack-messages.jsonl") }
    public nonisolated var channelsURL: URL { directory.appendingPathComponent("slack-channels.json") }
    public nonisolated var peopleURL: URL { directory.appendingPathComponent("slack-people.json") }

    // MARK: reading what is stored

    public func load() throws {
        guard !loaded else { return }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        if FileManager.default.fileExists(atPath: channelsURL.path) {
            let stored = try JSONDecoder().decode([Tracked].self, from: Data(contentsOf: channelsURL))
            trackedChannels = Dictionary(stored.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        }
        if FileManager.default.fileExists(atPath: peopleURL.path) {
            let stored = try JSONDecoder().decode([String: String].self, from: Data(contentsOf: peopleURL))
            names = stored
        }
        if FileManager.default.fileExists(atPath: transcriptURL.path) {
            let text = try String(contentsOf: transcriptURL, encoding: .utf8)
            index = [:]
            seen = []
            var containsUnfollowed = false
            for line in text.split(separator: "\n") {
                guard let message = try? JSONDecoder().decode(SlackMessage.self, from: Data(line.utf8)) else { continue }
                guard trackedChannels[message.channel] != nil else {
                    containsUnfollowed = true
                    continue
                }
                adopt(message)
            }
            if containsUnfollowed { try rewriteTranscript(index.values.flatMap { $0 }) }
        }
        loaded = true
    }

    private func adopt(_ message: SlackMessage) {
        let key = "\(message.channel)|\(message.ts)"
        guard seen.insert(key).inserted else { return }
        index[message.channel, default: []].append(message)
        if var entry = trackedChannels[message.channel],
           SlackMessage.time(message.ts) > SlackMessage.time(entry.lastTS ?? "") {
            entry.lastTS = message.ts
            trackedChannels[message.channel] = entry
        }
    }

    /// Sorted newest last, which is the order a transcript reads in.
    public func recent(channel: String? = nil, excluding excluded: Set<String> = [], limit: Int = 100) -> [SlackMessage] {
        try? load()
        let all: [SlackMessage]
        if let channel {
            all = excluded.contains(channel) ? [] : index[channel] ?? []
        } else {
            all = index.filter { !excluded.contains($0.key) }.values.flatMap { $0 }
        }
        return Array(all.sorted(by: SlackMessage.before).suffix(max(0, limit)))
    }

    public func actionItemSuggestions(as identity: SlackIdentity, excluding channels: Set<String>) -> [ActionItem] {
        recent(excluding: channels, limit: cap).reversed().compactMap { message in
            guard !Task.isCancelled,
                  let title = SlackActionItems.title(for: message, addressedTo: identity.userID) else { return nil }
            return ActionItem(slackMessage: message, identity: identity, title: title)
        }
    }

    public func message(channel: String, ts: String) -> SlackMessage? {
        try? load()
        return index[channel]?.first { $0.ts == ts }
    }

    public func summary() -> Summary {
        try? load()
        let newest = index.values.flatMap { $0 }.map(\.ts).max { SlackMessage.time($0) < SlackMessage.time($1) }
        return Summary(channels: trackedChannels.count,
                       messages: index.values.reduce(0) { $0 + $1.count }, newest: newest)
    }

    /// How many stored messages are newer than `ts` — what the sidebar badge counts.
    public func count(after ts: String?) -> Int {
        try? load()
        guard let ts, !ts.isEmpty else { return index.values.reduce(0) { $0 + $1.count } }
        let floor = SlackMessage.time(ts)
        return index.values.reduce(0) { total, items in
            total + items.filter { SlackMessage.time($0.ts) > floor }.count
        }
    }

    // MARK: who is who

    /// Keeps the workspace's user ID → name lookup, so a card shows `Ana` where Slack stores
    /// `U09Q41419DY`. Merged, not replaced: people who left stop appearing in `users.list` but
    /// their old messages still need a name.
    public func recordNames(_ incoming: [String: String]) throws {
        try load()
        guard incoming.contains(where: { names[$0.key] != $0.value }) else { return }
        names.merge(incoming) { _, new in new }
        try saveNames()
    }

    public func knownNames() -> [String: String] {
        try? load()
        return names
    }

    public func name(for user: String) -> String? {
        try? load()
        return names[user]
    }

    private func saveNames() throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(names).write(to: peopleURL, options: .atomic)
    }

    public func cursor(for channel: String) -> String? {
        try? load()
        return trackedChannels[channel]?.lastTS
    }

    public func tracked() -> [Tracked] {
        try? load()
        return trackedChannels.values.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    // MARK: following channels

    @discardableResult
    public func track(_ channel: SlackChannel) throws -> Tracked {
        try track([channel])[0]
    }

    @discardableResult
    public func track(_ channels: [SlackChannel]) throws -> [Tracked] {
        try load()
        guard !channels.isEmpty else { return [] }
        let previous = trackedChannels
        let entries = channels.map { channel in
            Tracked(id: channel.id, name: channel.name, isPrivate: channel.isPrivate,
                    lastTS: previous[channel.id]?.lastTS)
        }
        for entry in entries {
            trackedChannels[entry.id] = entry
        }
        do { try saveChannels() }
        catch {
            trackedChannels = previous
            throw error
        }
        return entries
    }

    public func untrack(_ channel: String) throws {
        try untrack([channel])
    }

    public func untrack(_ channels: Set<String>) throws {
        try load()
        let removed = channels.intersection(trackedChannels.keys)
        guard !removed.isEmpty else { return }
        let kept = index.filter { !removed.contains($0.key) }
        try rewriteTranscript(kept.values.flatMap { $0 })
        let previous = trackedChannels
        for channel in removed {
            for message in index.removeValue(forKey: channel) ?? [] {
                seen.remove("\(message.channel)|\(message.ts)")
            }
            trackedChannels.removeValue(forKey: channel)
        }
        do { try saveChannels() }
        catch {
            trackedChannels = previous
            throw error
        }
    }

    private func saveChannels() throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(tracked().map { $0 }).write(to: channelsURL, options: .atomic)
    }

    // MARK: storing what was fetched

    /// Appends only what is new, then moves each channel's cursor forward. Returns the count added.
    @discardableResult
    public func append(_ messages: [SlackMessage], now: Date = .now) throws -> Int {
        try load()
        var pending: [SlackMessage] = []
        var keys = Set<String>()
        var lines = Data()
        let encoder = JSONEncoder()
        for message in messages {
            let key = "\(message.channel)|\(message.ts)"
            guard trackedChannels[message.channel] != nil, !seen.contains(key), !message.text.isEmpty,
                  SlackMessage.time(message.ts) >= now.addingTimeInterval(-retention).timeIntervalSince1970,
                  keys.insert(key).inserted else { continue }
            let line = try encoder.encode(message)
            pending.append(message)
            lines.append(line)
            lines.append(0x0A)
        }
        guard !pending.isEmpty else { return 0 }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        if !FileManager.default.fileExists(atPath: transcriptURL.path) {
            FileManager.default.createFile(atPath: transcriptURL.path, contents: nil,
                                           attributes: [.posixPermissions: 0o600])
        }
        let handle = try FileHandle(forWritingTo: transcriptURL)
        defer { try? handle.close() }
        try handle.seekToEnd()
        let offset = try handle.offset()
        do {
            try handle.write(contentsOf: lines)
        } catch {
            try? handle.truncate(atOffset: offset)
            throw error
        }
        for message in pending { adopt(message) }
        try saveChannels()
        return pending.count
    }

    // MARK: housekeeping

    /// Drops messages past the retention window, then trims to the newest `cap`.
    @discardableResult
    public func prune(now: Date = .now) throws -> Int {
        try load()
        let floor = now.addingTimeInterval(-retention)
        var kept: [SlackMessage] = []
        var dropped = 0
        for message in index.values.flatMap({ $0 }).sorted(by: SlackMessage.before) {
            if Date(timeIntervalSince1970: SlackMessage.time(message.ts)) < floor { dropped += 1 } else { kept.append(message) }
        }
        if kept.count > cap {
            dropped += kept.count - cap
            kept = Array(kept.suffix(cap))
        }
        guard dropped > 0 else { return 0 }
        try rewriteTranscript(kept)
        index = Dictionary(grouping: kept, by: \.channel)
        seen = Set(kept.map { "\($0.channel)|\($0.ts)" })
        return dropped
    }

    public func clear() throws {
        try load()
        try rewriteTranscript([])
        try? FileManager.default.removeItem(at: peopleURL)
        names = [:]
        index = [:]
        seen = []
    }

    private func rewriteTranscript(_ messages: [SlackMessage]) throws {
        let encoder = JSONEncoder()
        var data = Data()
        for message in messages.sorted(by: SlackMessage.before) {
            data.append(try encoder.encode(message))
            data.append(0x0A)
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        try data.write(to: transcriptURL, options: .atomic)
    }

    // MARK: what an agent reads

    /// A compact transcript an agent can be handed in a prompt: newest last, per channel.
    public func digest(perChannel: Int = 12, channel: String? = nil,
                       excluding excluded: Set<String> = [], maxCharacters: Int? = nil) -> String {
        try? load()
        let channels = tracked().filter { !excluded.contains($0.id) && (channel == nil || $0.id == channel) }
        if channels.isEmpty, channel != nil { return "That Slack channel is not followed." }
        guard !channels.isEmpty else { return "No Slack channels are connected yet." }
        let messages = channels.flatMap { index[$0.id] ?? [] }
        let totals = Summary(channels: channels.count, messages: messages.count,
                             newest: messages.max(by: SlackMessage.before)?.ts)
        var lines = ["Slack context — \(totals.messages) messages in \(channels.count) channel"
                     + (channels.count == 1 ? "" : "s")
                     + (totals.newest.map { ", newest \(Self.stamp($0)) UTC" } ?? "") + "."]
        for channel in channels {
            let items = recent(channel: channel.id, limit: max(1, perChannel))
            lines.append("")
            lines.append(items.isEmpty ? "\(channel.label) (\(channel.id)) — nothing synced yet"
                                       : "\(channel.label) (\(channel.id))")
            for message in items {
                lines.append("  \(Self.stamp(message.ts)) \(clamped(display(message)))")
            }
        }
        let text = lines.joined(separator: "\n")
        if let maxCharacters, text.count > maxCharacters {
            return String(text.prefix(maxCharacters)) + "\n… Use a channel ID to read one followed channel at a time."
        }
        return text
    }

    /// One digest line's worth of a message: the person's name when it is known, and the text
    /// with Slack markup removed — a prompt should not carry `<@U123>` or `<url|label>`.
    private func display(_ message: SlackMessage) -> String {
        let who = message.user.flatMap { names[$0] } ?? message.author
            ?? (message.isBot ? "bot" : "someone")
        let said = SlackMarkup.plain(message.text, names: names).split(whereSeparator: \.isNewline).joined(separator: " ")
        return "\(message.isReply ? "↳ " : "")\(who): \(said)"
    }

    /// `2025-01-06 14:02`, in UTC, so the same message always reads the same in a test.
    static func stamp(_ ts: String) -> String {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(secondsFromGMT: 0) ?? .gmt
        let parts = calendar.dateComponents([.year, .month, .day, .hour, .minute],
                                            from: Date(timeIntervalSince1970: SlackMessage.time(ts)))
        return String(format: "%04d-%02d-%02d %02d:%02d", parts.year ?? 0, parts.month ?? 0,
                      parts.day ?? 0, parts.hour ?? 0, parts.minute ?? 0)
    }

    private func clamped(_ text: String, limit: Int = 400) -> String {
        text.count <= limit ? text : String(text.prefix(limit)) + "…"
    }
}

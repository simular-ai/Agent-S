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
    private var loaded = false

    public init(directory: URL, retention: TimeInterval = 30 * 24 * 60 * 60, cap: Int = 5_000) {
        self.directory = directory
        self.retention = retention
        self.cap = cap
    }

    public nonisolated var transcriptURL: URL { directory.appendingPathComponent("slack-messages.jsonl") }
    public nonisolated var channelsURL: URL { directory.appendingPathComponent("slack-channels.json") }

    // MARK: reading what is stored

    public func load() throws {
        guard !loaded else { return }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        if let data = try? Data(contentsOf: channelsURL),
           let stored = try? JSONDecoder().decode([Tracked].self, from: data) {
            trackedChannels = Dictionary(stored.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        }
        if let text = try? String(contentsOf: transcriptURL, encoding: .utf8) {
            for line in text.split(separator: "\n") {
                guard let message = try? JSONDecoder().decode(SlackMessage.self, from: Data(line.utf8)) else { continue }
                adopt(message)
            }
        }
        loaded = true
    }

    private func adopt(_ message: SlackMessage) {
        let key = "\(message.channel)|\(message.ts)"
        guard seen.insert(key).inserted else { return }
        index[message.channel, default: []].append(message)
    }

    /// Sorted newest last, which is the order a transcript reads in.
    public func recent(channel: String? = nil, limit: Int = 100) -> [SlackMessage] {
        try? load()
        let all: [SlackMessage]
        if let channel { all = index[channel] ?? [] } else { all = index.values.flatMap { $0 } }
        return Array(all.sorted(by: SlackMessage.before).suffix(max(0, limit)))
    }

    public func summary() -> Summary {
        try? load()
        let newest = index.values.compactMap { $0.last?.ts }.max { SlackMessage.time($0) < SlackMessage.time($1) }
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
        try load()
        var entry = trackedChannels[channel.id] ?? Tracked(id: channel.id, name: channel.name,
                                                           isPrivate: channel.isPrivate)
        entry.name = channel.name
        entry.isPrivate = channel.isPrivate
        trackedChannels[channel.id] = entry
        try saveChannels()
        return entry
    }

    public func untrack(_ channel: String) throws {
        try load()
        guard trackedChannels.removeValue(forKey: channel) != nil else { return }
        index[channel] = nil
        try saveChannels()
        try rewriteTranscript()
    }

    private func saveChannels() throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(tracked().map { $0 }).write(to: channelsURL, options: .atomic)
    }

    // MARK: storing what was fetched

    /// Appends only what is new, then moves each channel's cursor forward. Returns the count added.
    @discardableResult
    public func append(_ messages: [SlackMessage], now: Date = .now) throws -> Int {
        try load()
        var added = 0
        var lines = Data()
        let encoder = JSONEncoder()
        for message in messages {
            let key = "\(message.channel)|\(message.ts)"
            guard !seen.contains(key), !message.text.isEmpty else { continue }
            if SlackMessage.time(message.ts) < now.addingTimeInterval(-retention).timeIntervalSince1970 {
                continue
            }
            guard let line = try? encoder.encode(message) else { continue }
            seen.insert(key)
            index[message.channel, default: []].append(message)
            lines.append(line)
            lines.append(0x0A)
            added += 1
            if var entry = trackedChannels[message.channel],
               message.ts.compare(entry.lastTS ?? "", options: .numeric) == .orderedDescending {
                entry.lastTS = message.ts
                trackedChannels[message.channel] = entry
            }
        }
        guard added > 0 else { return 0 }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: transcriptURL.path) {
            FileManager.default.createFile(atPath: transcriptURL.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: transcriptURL)
        defer { try? handle.close() }
        try handle.seekToEnd()
        try handle.write(contentsOf: lines)
        try saveChannels()
        return added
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
        index = Dictionary(grouping: kept, by: \.channel)
        seen = Set(kept.map { "\($0.channel)|\($0.ts)" })
        try rewriteTranscript()
        return dropped
    }

    public func clear() throws {
        index = [:]
        seen = []
        try rewriteTranscript()
    }

    private func rewriteTranscript() throws {
        let encoder = JSONEncoder()
        var data = Data()
        for message in index.values.flatMap({ $0 }).sorted(by: SlackMessage.before) {
            if let line = try? encoder.encode(message) { data.append(line); data.append(0x0A) }
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try data.write(to: transcriptURL, options: .atomic)
    }

    // MARK: what an agent reads

    /// A compact transcript an agent can be handed in a prompt: newest last, per channel.
    public func digest(perChannel: Int = 12) -> String {
        try? load()
        let channels = tracked()
        guard !channels.isEmpty else { return "No Slack channels are connected yet." }
        let totals = summary()
        var lines = ["Slack context — \(totals.messages) messages in \(channels.count) channel"
                     + (channels.count == 1 ? "" : "s")
                     + (totals.newest.map { ", newest \(Self.stamp($0)) UTC" } ?? "") + "."]
        for channel in channels {
            let items = Array((index[channel.id] ?? []).suffix(max(1, perChannel)))
            lines.append("")
            lines.append(items.isEmpty ? "\(channel.label) (\(channel.id)) — nothing synced yet"
                                       : "\(channel.label) (\(channel.id))")
            for message in items {
                lines.append("  \(Self.stamp(message.ts)) \(clamped(message.display))")
            }
        }
        return lines.joined(separator: "\n")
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

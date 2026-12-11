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
    private var threadOnly = Set<String>()

    /// Extends the existing JSONL message format. Older lines were all from channel history.
    private struct TranscriptEntry: Codable {
        private enum CodingKeys: String, CodingKey { case threadOnly }
        let message: SlackMessage
        let threadOnly: Bool

        init(message: SlackMessage, threadOnly: Bool) {
            self.message = message
            self.threadOnly = threadOnly
        }

        init(from decoder: Decoder) throws {
            message = try SlackMessage(from: decoder)
            let fields = try decoder.container(keyedBy: CodingKeys.self)
            threadOnly = try fields.decodeIfPresent(Bool.self, forKey: .threadOnly) ?? false
        }

        func encode(to encoder: Encoder) throws {
            try message.encode(to: encoder)
            if threadOnly {
                var fields = encoder.container(keyedBy: CodingKeys.self)
                try fields.encode(true, forKey: .threadOnly)
            }
        }
    }

    private struct Person: Codable, Equatable {
        let name: String
        let avatarURL: URL?
    }

    struct Thread: Hashable, Sendable {
        let channel: String
        let ts: String

        init(_ message: SlackMessage) {
            channel = message.channel
            ts = message.threadRoot
        }
    }

    private struct ThreadStatus: Codable, Equatable {
        var latestReply: String?
        var acknowledgments: [String: Bool]?
    }

    private var people: [String: Person] = [:]
    private var threadStatuses: [String: [String: ThreadStatus]] = [:]
    private var loaded = false

    public init(directory: URL, retention: TimeInterval = 30 * 24 * 60 * 60, cap: Int = 5_000) {
        self.directory = directory
        self.retention = retention
        self.cap = cap
    }

    public nonisolated var transcriptURL: URL { directory.appendingPathComponent("slack-messages.jsonl") }
    public nonisolated var channelsURL: URL { directory.appendingPathComponent("slack-channels.json") }
    public nonisolated var peopleURL: URL { directory.appendingPathComponent("slack-people.json") }

    private nonisolated var attentionURL: URL { directory.appendingPathComponent("slack-attention.json") }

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
            let data = try Data(contentsOf: peopleURL)
            if let stored = try? JSONDecoder().decode([String: Person].self, from: data) {
                people = stored
            } else {
                people = try JSONDecoder().decode([String: String].self, from: data)
                    .mapValues { Person(name: $0, avatarURL: nil) }
            }
        }
        if FileManager.default.fileExists(atPath: transcriptURL.path) {
            let text = try String(contentsOf: transcriptURL, encoding: .utf8)
            index = [:]
            seen = []
            threadOnly = []
            var containsUnfollowed = false
            for line in text.split(separator: "\n") {
                guard let entry = try? JSONDecoder().decode(TranscriptEntry.self, from: Data(line.utf8)) else { continue }
                let message = entry.message
                guard trackedChannels[message.channel] != nil else {
                    containsUnfollowed = true
                    continue
                }
                adopt(message)
                if entry.threadOnly {
                    threadOnly.insert(message.id)
                } else {
                    advanceHistoryCursor(with: message)
                }
            }
            if containsUnfollowed { try rewriteTranscript(index.values.flatMap { $0 }) }
        }
        if let data = try? Data(contentsOf: attentionURL),
           let stored = try? JSONDecoder().decode([String: [String: ThreadStatus]].self, from: data) {
            threadStatuses = stored.filter { trackedChannels[$0.key] != nil }
        }
        loaded = true
    }

    private func adopt(_ message: SlackMessage) {
        guard seen.insert(message.id).inserted else { return }
        index[message.channel, default: []].append(message)
    }

    private func advanceHistoryCursor(with message: SlackMessage) {
        guard var entry = trackedChannels[message.channel],
              SlackMessage.time(message.ts) > SlackMessage.time(entry.lastTS ?? "") else { return }
        entry.lastTS = message.ts
        trackedChannels[message.channel] = entry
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

    public struct Attention: Sendable {
        public let pending: [SlackMessage]
        public let suggestions: [ActionItem]
        public let addressedPaths: Set<String>
        public let pendingPaths: Set<String>
        public let repliedMessageIDs: Set<String>
    }

    public func attention(as identity: SlackIdentity, excluding channels: Set<String>) -> Attention {
        let messages = recent(excluding: channels, limit: cap).reversed()
        let replies = latestReplies(in: messages, by: identity.userID)
        var pending: [SlackMessage] = []
        var suggestions: [ActionItem] = []
        var addressedPaths = Set<String>()
        var pendingPaths = Set<String>()
        var repliedMessageIDs = Set<String>()
        // A stored message keeps the raw ID Slack sent; the name comes from people.json.
        let names = knownNames()
        for message in messages {
            guard !Task.isCancelled else { break }
            let status = threadStatuses[message.channel]?[message.threadRoot]
            let latest = max(SlackMessage.time(replies[Thread(message)] ?? ""),
                             SlackMessage.time(status?.latestReply ?? ""))
            let acknowledged = status?.acknowledgments?[message.ts] ?? message.acknowledged(by: identity.userID)
            let replied = latest > SlackMessage.time(message.ts)
            if replied { repliedMessageIDs.insert(message.id) }
            let addressed = acknowledged || replied
            if let workspace = identity.teamID,
               let url = ActionItem.slackURL(workspace: workspace, channel: message.channel, timestamp: message.ts) {
                if addressed { addressedPaths.insert(url.path) } else { pendingPaths.insert(url.path) }
            }
            if !addressed, let title = SlackActionItems.title(for: message, addressedTo: identity.userID) {
                pending.append(message)
                if let item = ActionItem(slackMessage: message, identity: identity, title: title,
                                         names: names) { suggestions.append(item) }
            }
        }
        return Attention(pending: pending, suggestions: suggestions, addressedPaths: addressedPaths,
                         pendingPaths: pendingPaths, repliedMessageIDs: repliedMessageIDs)
    }

    public func actionItemSuggestions(as identity: SlackIdentity, excluding channels: Set<String>) -> [ActionItem] {
        attention(as: identity, excluding: channels).suggestions
    }

    func threadsToRefresh(for user: String, excluding channels: Set<String>) -> [Thread] {
        let recentMessages = recent(excluding: channels, limit: cap).reversed()
        let requests = recentMessages.filter { SlackActionItems.title(for: $0, addressedTo: user) != nil }
        // Poll the roots the feed can show, including posts that had no replies when first synced.
        // Replies do not appear in incremental channel history unless broadcast to the channel.
        let feed = Array(recentMessages.prefix(40)) + recentMessages.lazy.filter { !$0.isReply }.prefix(40)
        var seen = Set<Thread>()
        return (requests + feed).map(Thread.init).filter { seen.insert($0).inserted }
    }

    public struct MessageContext: Equatable, Sendable {
        public let thread: [SlackMessage]
        public let nearby: [SlackMessage]

        public init(thread: [SlackMessage], nearby: [SlackMessage]) {
            self.thread = thread
            self.nearby = nearby
        }
    }

    public func context(around message: SlackMessage) -> MessageContext? {
        try? load()
        guard trackedChannels[message.channel] != nil else { return nil }
        let messages = (index[message.channel] ?? []).sorted(by: SlackMessage.before)
        let thread = messages.filter { $0.threadRoot == message.threadRoot }
        let rootTime = SlackMessage.time(message.threadRoot)
        let channelPosts = messages.filter { !$0.isReply && $0.ts != message.threadRoot }
        let before = channelPosts.filter { SlackMessage.time($0.ts) < rootTime }.suffix(2)
        let after = channelPosts.filter { SlackMessage.time($0.ts) > rootTime }.prefix(2)
        return MessageContext(thread: thread, nearby: Array(before) + Array(after))
    }

    private func latestReplies(in messages: some Sequence<SlackMessage>, by user: String) -> [Thread: String] {
        var latest: [Thread: String] = [:]
        for message in messages where message.isReply && message.user == user && !message.isBot {
            let thread = Thread(message)
            if SlackMessage.time(message.ts) > SlackMessage.time(latest[thread] ?? "") { latest[thread] = message.ts }
        }
        return latest
    }

    @discardableResult
    public func recordThread(channel: String, root: String, messages: [SlackMessage], user: String,
                             now: Date = .now) throws -> Int {
        try load()
        let members = messages.filter { $0.channel == channel && $0.threadRoot == root }
        guard members.contains(where: { $0.ts == root }), trackedChannels[channel] != nil else { return 0 }
        let reply = latestReplies(in: members, by: user).values.first
        let added = try append(members, now: now, advancesHistory: false)
        let acknowledgments = Dictionary(members.map { ($0.ts, $0.acknowledged(by: user)) },
                                         uniquingKeysWith: { _, latest in latest })
        try updateThread(channel: channel, thread: root, reply: reply, acknowledgments: acknowledgments)
        return added
    }

    public func recordPostedReply(_ message: SlackMessage) throws {
        try recordReply(channel: message.channel, thread: message.threadRoot, timestamp: message.ts)
        try append([message], now: .now, advancesHistory: false)
    }

    public func recordReply(channel: String, thread: String, timestamp: String) throws {
        try load()
        guard trackedChannels[channel] != nil else { return }
        try updateThread(channel: channel, thread: thread, reply: timestamp, acknowledgments: nil)
    }

    private func updateThread(channel: String, thread: String, reply: String?, acknowledgments: [String: Bool]?) throws {
        let previous = threadStatuses[channel]?[thread]
        var status = previous ?? ThreadStatus()
        if let reply, SlackMessage.time(reply) > SlackMessage.time(status.latestReply ?? "") {
            status.latestReply = reply
        }
        if let acknowledgments {
            status.acknowledgments = acknowledgments
        }
        guard status != previous else { return }
        threadStatuses[channel, default: [:]][thread] = status
        do { try saveAttention() }
        catch {
            threadStatuses[channel]?[thread] = previous
            throw error
        }
    }

    private func saveAttention() throws {
        try JSONEncoder().encode(threadStatuses).write(to: attentionURL, options: .atomic)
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

    /// Keep cached profiles for people who have left the workspace.
    public func recordPeople(_ users: [SlackUser]) throws {
        try load()
        var updated = people
        for user in users { updated[user.id] = Person(name: user.label, avatarURL: user.avatarURL) }
        try savePeople(updated)
    }

    public func recordNames(_ incoming: [String: String]) throws {
        try load()
        var updated = people
        for (id, name) in incoming { updated[id] = Person(name: name, avatarURL: people[id]?.avatarURL) }
        try savePeople(updated)
    }

    public func knownNames() -> [String: String] {
        try? load()
        return people.mapValues(\.name)
    }

    public func knownAvatars() -> [String: URL] {
        try? load()
        return people.compactMapValues(\.avatarURL)
    }

    public func name(for user: String) -> String? {
        try? load()
        return people[user]?.name
    }

    private func savePeople(_ updated: [String: Person]) throws {
        guard updated != people else { return }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(updated).write(to: peopleURL, options: .atomic)
        people = updated
    }

    public func cursor(for channel: String) -> String? {
        try? load()
        return trackedChannels[channel]?.lastTS
    }

    /// History outside the local retention window will be discarded by append.
    func historyCursor(for channel: String, now: Date) -> String? {
        guard let saved = cursor(for: channel) else { return nil }
        let floor = now.addingTimeInterval(-retention).timeIntervalSince1970
        return SlackMessage.time(saved) >= floor
            ? saved
            : String(format: "%.6f", locale: Locale(identifier: "en_US_POSIX"), floor)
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
                seen.remove(message.id)
                threadOnly.remove(message.id)
            }
            trackedChannels.removeValue(forKey: channel)
        }
        do { try saveChannels() }
        catch {
            trackedChannels = previous
            throw error
        }
        for channel in removed { threadStatuses.removeValue(forKey: channel) }
        try? saveAttention()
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
        try append(messages, now: now, advancesHistory: true)
    }

    @discardableResult
    private func append(_ messages: [SlackMessage], now: Date, advancesHistory: Bool) throws -> Int {
        try load()
        var pending: [SlackMessage] = []
        var keys = Set<String>()
        var lines = Data()
        let encoder = JSONEncoder()
        for message in messages {
            guard trackedChannels[message.channel] != nil, !seen.contains(message.id), !message.text.isEmpty,
                  SlackMessage.time(message.ts) >= now.addingTimeInterval(-retention).timeIntervalSince1970,
                  keys.insert(message.id).inserted else { continue }
            let line = try encoder.encode(TranscriptEntry(message: message, threadOnly: !advancesHistory))
            pending.append(message)
            lines.append(line)
            lines.append(0x0A)
        }
        if !pending.isEmpty {
            try writeTranscriptLines(lines)
            for message in pending { adopt(message) }
            if !advancesHistory { threadOnly.formUnion(keys) }
        }
        if advancesHistory {
            // A broadcast reply may already have arrived via conversations.replies.
            let previous = trackedChannels
            for message in messages where seen.contains(message.id) { advanceHistoryCursor(with: message) }
            if trackedChannels != previous {
                do { try saveChannels() }
                catch {
                    trackedChannels = previous
                    throw error
                }
            }
        }
        return pending.count
    }

    private func writeTranscriptLines(_ lines: Data) throws {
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
        seen = Set(kept.map(\.id))
        threadOnly.formIntersection(seen)
        let roots = Dictionary(grouping: kept, by: \.channel).mapValues { Set($0.map(\.threadRoot)) }
        for channel in Array(threadStatuses.keys) {
            threadStatuses[channel] = threadStatuses[channel]?.filter { roots[channel]?.contains($0.key) == true }
        }
        try? saveAttention()
        return dropped
    }

    public func clear() throws {
        try load()
        try rewriteTranscript([])
        try? FileManager.default.removeItem(at: peopleURL)
        people = [:]
        try? FileManager.default.removeItem(at: attentionURL)
        threadStatuses = [:]
        index = [:]
        seen = []
        threadOnly = []
    }

    private func rewriteTranscript(_ messages: [SlackMessage]) throws {
        let encoder = JSONEncoder()
        var data = Data()
        for message in messages.sorted(by: SlackMessage.before) {
            data.append(try encoder.encode(TranscriptEntry(message: message, threadOnly: threadOnly.contains(message.id))))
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
        let names = knownNames()
        var lines = ["Slack context — \(totals.messages) messages in \(channels.count) channel"
                     + (channels.count == 1 ? "" : "s")
                     + (totals.newest.map { ", newest \(Self.stamp($0)) UTC" } ?? "") + "."]
        for channel in channels {
            let items = recent(channel: channel.id, limit: max(1, perChannel))
            lines.append("")
            lines.append(items.isEmpty ? "\(channel.label) (\(channel.id)) — nothing synced yet"
                                       : "\(channel.label) (\(channel.id))")
            for message in items {
                lines.append("  \(Self.stamp(message.ts)) \(clamped(display(message, names: names)))")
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
    private func display(_ message: SlackMessage, names: [String: String]) -> String {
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

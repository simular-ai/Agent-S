import Foundation

/// One pass over the followed channels: ask for what came after each cursor, store it, move the
/// cursor. Each channel fails on its own, so one bad channel doesn't cost the others.
public actor SlackSync {
    public struct Tick: Equatable, Sendable {
        public let at: Date
        public let channels: Int
        public let added: Int
        public let errors: [String: String]

        public init(at: Date, channels: Int, added: Int, errors: [String: String]) {
            self.at = at
            self.channels = channels
            self.added = added
            self.errors = errors
        }

        /// `true` when the token itself is the problem — the app has to ask the person to connect again.
        public var needsReconnect: Bool {
            errors.values.contains { SlackAPIError(code: $0).needsReconnect }
        }
    }

    private let client: SlackClient
    private let inbox: SlackInbox
    private let pageSize: Int
    private let userID: String?
    private var checkedThreads: [SlackInbox.Thread: Date] = [:]
    private var lastTick: Tick?
    private var interruptedHistory: SlackClient.HistoryFetch?
    private var syncing = false

    public init(client: SlackClient, inbox: SlackInbox, pageSize: Int = 15, userID: String? = nil) {
        self.client = client
        self.inbox = inbox
        self.pageSize = pageSize
        self.userID = userID
    }

    public func last() -> Tick? { lastTick }

    /// Channels the token's user is in, added to the followed list. Names refresh, cursors stay.
    public func followMemberChannels() async throws -> [SlackChannel] {
        let channels = try await client.memberChannels()
        for channel in channels { try await inbox.track(channel) }
        return channels
    }

    var historyRetryAfter: Date? { get async { await client.historyRetryAfter } }

    public func tick(now: Date = .now) async -> Tick {
        guard !syncing else { return lastTick ?? Tick(at: now, channels: 0, added: 0, errors: [:]) }
        syncing = true
        defer { syncing = false }
        let channels = await inbox.tracked()
        let first = channels.firstIndex { $0.id == interruptedHistory?.channel } ?? 0
        let ordered = channels[first...] + channels[..<first]
        let previous = interruptedHistory
        interruptedHistory = nil
        var added = 0
        var errors: [String: String] = [:]
        for channel in ordered {
            if Task.isCancelled { break }
            let fetch = previous?.channel == channel.id ? previous : nil
            var history: SlackClient.HistoryFetch
            if let fetch {
                history = fetch
            } else {
                let oldest = await inbox.historyCursor(for: channel.id, now: now)
                history = SlackClient.HistoryFetch(channel: channel.id, oldest: oldest, limit: pageSize)
            }
            do {
                let messages = try await client.history(&history)
                try Task.checkCancellation()
                added += try await inbox.append(messages, now: now)
            } catch {
                if Task.isCancelled {
                    interruptedHistory = fetch
                    break
                }
                let failure = error as? SlackAPIError ?? SlackAPIError(code: "failed")
                errors[channel.id] = failure.code
                if failure.channelUnavailable { try? await inbox.untrack(channel.id) }
                if failure.code == "ratelimited" {
                    interruptedHistory = history
                    break
                }
            }
        }
        _ = try? await inbox.prune(now: now)
        if let userID, !Task.isCancelled {
            await refreshThreadAttention(user: userID, excluding: Set(errors.keys), now: now)
        }
        let tick = Tick(at: now, channels: channels.count, added: added, errors: errors)
        lastTick = tick
        return tick
    }

    private func refreshThreadAttention(user: String, excluding channels: Set<String>, now: Date) async {
        let threads = await inbox.attentionThreads(for: user, excluding: channels)
        let known = Set(threads)
        checkedThreads = checkedThreads.filter { known.contains($0.key) }
        // Give new threads priority, then revisit the least recently checked. Keep the
        // number of thread checks bounded and let SlackClient honor any retry-after for this method.
        let ordered = threads.sorted { checkedThreads[$0, default: .distantPast] < checkedThreads[$1, default: .distantPast] }
        for thread in ordered.prefix(8) {
            guard !Task.isCancelled else { return }
            do {
                let messages = try await client.replies(channel: thread.channel, thread: thread.ts)
                try Task.checkCancellation()
                try await inbox.recordThread(thread, messages: messages, user: user)
            } catch let error as SlackAPIError where error.code == "ratelimited" || error.needsReconnect {
                return
            } catch {
                // Keep previous evidence and give other threads a turn before retrying.
            }
            checkedThreads[thread] = now
        }
    }
}

/// The routine half: a tick every `interval`, so the transcript is already there when an agent
/// asks for it instead of the agent waiting on Slack.
public actor SlackRoutine {
    private var task: Task<Void, Never>?
    private let sync: SlackSync
    private let interval: Duration
    private let report: @Sendable (SlackSync.Tick) async -> Void

    public init(sync: SlackSync, every seconds: Double = 60,
                report: @escaping @Sendable (SlackSync.Tick) async -> Void) {
        self.sync = sync
        self.interval = .seconds(max(0.01, seconds))
        self.report = report
    }

    public var isRunning: Bool { task != nil }

    public func start() {
        guard task == nil else { return }
        let sync = sync
        let interval = interval
        let report = report
        task = Task {
            while !Task.isCancelled {
                let tick = await sync.tick()
                guard !Task.isCancelled else { break }
                await report(tick)
                let retryAfter = await sync.historyRetryAfter?.timeIntervalSinceNow ?? 0
                do { try await Task.sleep(for: max(interval, .seconds(retryAfter))) } catch { break }
            }
        }
    }

    public func stop() async {
        let running = task
        running?.cancel()
        await running?.value
        task = nil
    }
}

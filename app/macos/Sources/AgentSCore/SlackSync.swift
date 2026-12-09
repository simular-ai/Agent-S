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
    private var lastTick: Tick?
    private var resumeAtChannel: String?

    public init(client: SlackClient, inbox: SlackInbox, pageSize: Int = 50) {
        self.client = client
        self.inbox = inbox
        self.pageSize = pageSize
    }

    public func last() -> Tick? { lastTick }

    /// Channels the token's user is in, added to the followed list. Names refresh, cursors stay.
    public func followMemberChannels() async throws -> [SlackChannel] {
        let channels = try await client.memberChannels()
        for channel in channels { try await inbox.track(channel) }
        return channels
    }

    public func tick(now: Date = .now) async -> Tick {
        let channels = await inbox.tracked()
        let first = channels.firstIndex { $0.id == resumeAtChannel } ?? 0
        let ordered = channels[first...] + channels[..<first]
        resumeAtChannel = nil
        var added = 0
        var errors: [String: String] = [:]
        for channel in ordered {
            if Task.isCancelled { break }
            do {
                let oldest = await inbox.cursor(for: channel.id)
                let messages = try await client.history(channel: channel.id, oldest: oldest, limit: pageSize)
                try Task.checkCancellation()
                added += try await inbox.append(messages, now: now)
            } catch {
                if Task.isCancelled { break }
                let failure = error as? SlackAPIError ?? SlackAPIError(code: "failed")
                errors[channel.id] = failure.code
                if failure.channelUnavailable { try? await inbox.untrack(channel.id) }
                if failure.code == "ratelimited" {
                    resumeAtChannel = channel.id
                    break
                }
            }
        }
        _ = try? await inbox.prune(now: now)
        let tick = Tick(at: now, channels: channels.count, added: added, errors: errors)
        lastTick = tick
        return tick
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
                do { try await Task.sleep(for: interval) } catch { break }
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

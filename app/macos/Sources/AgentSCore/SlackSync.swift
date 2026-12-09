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
        var added = 0
        var errors: [String: String] = [:]
        for channel in channels {
            do {
                let oldest = await inbox.cursor(for: channel.id)
                let messages = try await client.history(channel: channel.id, oldest: oldest, limit: pageSize)
                added += try await inbox.append(messages, now: now)
            } catch {
                errors[channel.id] = (error as? SlackAPIError)?.code ?? "failed"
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
                await report(await sync.tick())
                do { try await Task.sleep(for: interval) } catch { break }
            }
        }
    }

    public func stop() {
        task?.cancel()
        task = nil
    }
}

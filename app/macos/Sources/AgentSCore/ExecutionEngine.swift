import Foundation

/// One instance per trust boundary. Step and route identifiers must be static, content-free keys.
/// Plans name registered operations only. Callers retain control of capabilities and consent.
public actor ExecutionEngine<Step: Hashable & Sendable> {
    public enum Kind: Int, Sendable { case deterministic, local, hosted }
    public enum Failure: Error { case invalidPlan, unavailable, denied, unverified }

    public struct Output: Sendable {
        public let text: String
        public let tokens: Int?
        public let costUSD: Double?

        public init(_ text: String, tokens: Int? = nil, costUSD: Double? = nil) {
            self.text = text
            self.tokens = tokens
            self.costUSD = costUSD
        }
    }

    public struct State: Sendable {
        public let input: String
        public fileprivate(set) var results: [Output] = []
        public var latest: String { results.last?.text ?? input }
    }

    public struct Route: Sendable {
        let id: String
        let kind: Kind
        let run: @Sendable (State) async throws -> Output

        public init(_ id: String, kind: Kind, run: @escaping @Sendable (State) async throws -> Output) {
            self.id = id
            self.kind = kind
            self.run = run
        }
    }

    public struct Event: Sendable {
        public let step: Step
        public let route: String
        public let elapsed: Duration
        public let modelCalls: Int
        public let tokens: Int?
        public let costUSD: Double?
        public let verified: Bool
        public let replay: Bool
    }

    private struct History {
        var latency: Double
        var failureRate: Double
        var score: Double { latency + failureRate * 30 }
    }

    private var history: [Step: [String: History]] = [:]
    private var workflows: [String: [Step]] = [:]
    private let adaptive: Bool

    public init(adaptive: Bool = false) { self.adaptive = adaptive }

    /// A nil workflow disables learning. Version keys when plan semantics change.
    /// Only register interchangeable routes. Each model route represents one inference request.
    public func execute(
        input: String, workflow: String? = nil,
        plan: @Sendable () -> AsyncThrowingStream<[Step], Error>,
        routes: @Sendable (Step, State) -> [Route],
        authorize: @Sendable (Step, String, State) async throws -> Bool,
        verify: @Sendable (Step, State, Output) -> Bool,
        complete: @Sendable ([Step], State) -> Bool,
        trace: @Sendable (Event) -> Void
    ) async throws -> State {
        try Task.checkCancellation()
        let saved = workflow.flatMap { workflows[$0] }
        let stream = saved.map { Self.batch($0) } ?? plan()
        var state = State(input: input)
        var steps: [Step] = []
        do {
            for try await batch in stream {
                guard !batch.isEmpty, batch.count <= 64 - steps.count else { throw Failure.invalidPlan }
                for step in batch {
                    try Task.checkCancellation()
                    let candidates = routes(step, state)
                    guard let route = select(step, candidates) else { throw Failure.unavailable }
                    guard try await authorize(step, route.id, state) else { throw Failure.denied }
                    try Task.checkCancellation()
                    let start = ContinuousClock.now
                    var result: Output?
                    var valid = false
                    defer {
                        let elapsed = start.duration(to: .now)
                        if adaptive && !Task.isCancelled {
                            record(step, route.id, elapsed, valid)
                        }
                        trace(Event(step: step, route: route.id, elapsed: elapsed,
                                    modelCalls: route.kind == .deterministic ? 0 : 1,
                                    tokens: result?.tokens, costUSD: result?.costUSD,
                                    verified: valid, replay: saved != nil))
                    }
                    let output = try await route.run(state)
                    result = output
                    try Task.checkCancellation()
                    guard verify(step, state, output) else { throw Failure.unverified }
                    valid = true
                    state.results.append(output)
                    steps.append(step)
                }
            }
            try Task.checkCancellation()
            guard !steps.isEmpty, complete(steps, state) else { throw Failure.invalidPlan }
            if let workflow, workflows.count < 128 { workflows[workflow] = steps }
            return state
        } catch {
            if let workflow, saved != nil { workflows[workflow] = nil }
            throw error
        }
    }

    public static func batch(_ steps: [Step]) -> AsyncThrowingStream<[Step], Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(steps)
            continuation.finish()
        }
    }

    private func select(_ step: Step, _ routes: [Route]) -> Route? {
        let ordered = routes.sorted { $0.kind.rawValue < $1.kind.rawValue }
        guard adaptive, let stats = history[step] else { return ordered.first }
        // Prefer the default until it fails. Never expand the caller's eligible set.
        return ordered.min { (stats[$0.id]?.score ?? 30) < (stats[$1.id]?.score ?? 30) }
    }

    private func record(_ step: Step, _ id: String, _ duration: Duration, _ success: Bool) {
        let parts = duration.components
        let seconds = Double(parts.seconds) + Double(parts.attoseconds) / 1e18
        let failed = success ? 0.0 : 1.0
        let old = history[step]?[id]
        history[step, default: [:]][id] = History(
            latency: 0.8 * (old?.latency ?? seconds) + 0.2 * seconds,
            failureRate: 0.8 * (old?.failureRate ?? failed) + 0.2 * failed)
    }
}

import Foundation
import Testing
@testable import AgentSCore

private typealias Engine = ExecutionEngine<String>

private func run(_ engine: Engine, _ input: String, allow: Bool = true,
                 plan: @Sendable () -> AsyncThrowingStream<[String], Error> = { Engine.batch(["trim", "report"]) },
                 trace: @Sendable (Engine.Event) -> Void = { _ in }) async throws -> String {
    try await engine.execute(
        input: input, workflow: "report-v1", plan: plan,
        routes: { step, _ in
            switch step {
            case "trim":
                return [.init("native", kind: .deterministic) {
                    .init($0.latest.trimmingCharacters(in: .whitespaces))
                }]
            case "report":
                return [
                    .init("cloud", kind: .hosted) { .init("remote " + $0.latest, tokens: 4, costUSD: 0.001) },
                    .init("device", kind: .local) { .init($0.latest == "bad" ? "" : "local " + $0.latest) },
                ]
            default: return []
            }
        },
        authorize: { _, _, _ in allow },
        verify: { _, _, result in !result.text.isEmpty },
        complete: { steps, _ in steps == ["trim", "report"] },
        trace: trace).latest
}

@Suite struct ExecutionEngineTests {
    @Test func replayRebindsAndReauthorizes() async throws {
        let engine = Engine()
        let initial = try await run(engine, " first ")
        #expect(initial == "local first")
        let next = try await run(engine, " second ", plan: { Engine.batch([]) }) { event in
            #expect(event.replay)
        }
        #expect(next == "local second")
        await #expect(throws: Engine.Failure.denied) { try await run(engine, "third", allow: false) }
        await #expect(throws: Engine.Failure.invalidPlan) {
            try await run(engine, "fourth", plan: { Engine.batch([]) })
        }
    }

    @Test func failureChangesNextRouteWithoutRetry() async throws {
        let engine = Engine(adaptive: true)
        await #expect(throws: Engine.Failure.unverified) { try await run(engine, "bad") }
        let result = try await run(engine, " good ", plan: { Engine.batch(["trim", "report"]) }) { event in
            #expect(!event.replay)
            if event.step == "report" {
                #expect(event.tokens == 4 && event.modelCalls == 1 && event.costUSD == 0.001)
            }
        }
        #expect(result == "remote good")
    }

    @Test func streamStartsBeforePlanFinishes() async throws {
        let (stream, writer) = AsyncThrowingStream<[String], Error>.makeStream()
        writer.yield(["trim"])
        let result = try await run(Engine(), " streamed ", plan: { stream }) { event in
            if event.step == "trim" {
                #expect(event.modelCalls == 0)
                writer.yield(["report"])
                writer.finish()
            }
        }
        #expect(result == "local streamed")
    }

    @Test func invalidPlansStop() async {
        for steps in [[], ["trim"], Array(repeating: "trim", count: 65)] {
            await #expect(throws: Engine.Failure.invalidPlan) {
                try await run(Engine(), "test", plan: { Engine.batch(steps) })
            }
        }
        await #expect(throws: Engine.Failure.unavailable) {
            try await run(Engine(), "test", plan: { Engine.batch(["unknown"]) })
        }
    }

    @Test func cancellationStopsDependentSteps() async {
        let task = Task {
            try await run(Engine(), "test", plan: { Engine.batch(["trim", "report"]) }) { event in
                #expect(event.step == "trim")
                withUnsafeCurrentTask { $0?.cancel() }
            }
        }
        await #expect(throws: CancellationError.self) { try await task.value }
    }
}

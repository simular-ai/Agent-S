import Foundation

@main struct Benchmark {
    typealias Engine = ExecutionEngine<String>

    static func main() async throws {
        for mode in ["fixed", "routed", "replay"] {
            let engine = Engine(adaptive: true)
            var samples: [Double] = []
            var calls = 0
            var cost = 0.0
            var successes = 0
            for index in 1...100 {
                let start = ContinuousClock.now
                let state = try await engine.execute(
                    input: "1,2,\(index)", workflow: mode == "replay" ? "sum-v1" : nil,
                    plan: { Engine.batch(["sum", "format"]) },
                    routes: { step, _ in
                        let transform: @Sendable (String) -> String = { input in
                            step == "sum" ? String(input.split(separator: ",").compactMap { Int($0) }.reduce(0, +))
                                : "Total: " + input
                        }
                        let simulated = Engine.Route("fixture", kind: .hosted) { state in
                            try await Task.sleep(for: .milliseconds(2))
                            return .init(transform(state.latest), tokens: 10, costUSD: 0.0001)
                        }
                        return mode == "fixed" ? [simulated] : [simulated, .init("native", kind: .deterministic) {
                            .init(transform($0.latest), tokens: 0, costUSD: 0)
                        }]
                    },
                    authorize: { _, _, _ in true },
                    verify: { step, _, output in
                        step == "sum" ? Int(output.text) != nil : output.text.hasPrefix("Total: ")
                    },
                    complete: { steps, _ in steps == ["sum", "format"] },
                    trace: { _ in })
                let elapsed = start.duration(to: .now).components
                samples.append(Double(elapsed.seconds) * 1000 + Double(elapsed.attoseconds) / 1e15)
                if state.latest == "Total: \(index + 3)" { successes += 1 }
                calls += state.results.filter { ($0.tokens ?? 0) > 0 }.count
                cost += state.results.compactMap(\.costUSD).reduce(0, +)
            }
            samples.sort()
            print("\(mode) correct=\(successes)/100 median_ms=\(samples[49]) p95_ms=\(samples[94]) simulated_calls=\(calls) simulated_USD=\(cost)")
            precondition(successes == 100)
        }
    }
}

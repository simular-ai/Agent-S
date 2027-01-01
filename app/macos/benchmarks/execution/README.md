# Checked execution experiment

Use Settings → Experimental → Execution Engine to enable or disable the engine
for the next handoff draft. The choice persists across launches. Before a choice
is saved, the default is off unless launched with `AGENT_S_EXECUTION_ENGINE=1`.
Quitting discards process-local plans.
The caller selects one tool-free backend. Every draft still makes a fresh request.
The debug log category ExecutionEngine reports timing, attempted calls, available token
counts, verification and replay status. No prompts or outputs are logged by the engine.

## Integration contract

- Use one engine per trust boundary and static step identifiers. Supply fresh input,
  eligible routes and authorization checks for every run. Never put user data in keys.
- A versioned workflow key opts into caching the verified sequence of operations.
  Only use it for plans invariant across inputs. A failed replay evicts the sequence.
  There is no persistent storage, semantic task matching or automatic retry.
- Stream complete batches from a trusted planner. Cap producer buffering and cancel
  upstream work on termination. Earlier operations can finish before a later failure.
  Use idempotent operations and check prerequisites before dispatch. No rollback is provided.
- Adaptive routing is a separate constructor opt-in. It ranks interchangeable candidates
  by smoothed seconds plus 30 seconds times observed failure rate. Unseen routes score 30.
  Handoff keeps its fixed provider. The benchmark and tests exercise multiple candidates.
- Codex and Claude internal loops, Sandbox and Box execution are unchanged. No new tool,
  network destination or approval bypass is exposed. Provider billing and live agent
  speedups remain unmeasured. Token counts are optional and costs require caller input.

## Reproduce from app/macos

```sh
swift test --filter 'ExecutionEngineTests|HandoffDraft'
swiftc -O -swift-version 6 Sources/AgentSCore/ExecutionEngine.swift benchmarks/execution/Benchmark.swift -o .build/execution-benchmark
.build/execution-benchmark
```

The fixture sums and formats 100 changing inputs per mode. The fixed route sleeps
2 ms per operation and assigns 10 tokens and USD 0.0001 per call. Routed and replay
modes use native Swift. Replay includes its first learning run. Compare routed to
replay to isolate plan reuse. Scheduling noise can exceed the cost of this tiny plan.

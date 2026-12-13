#!/bin/sh
set -eu
benchmark="$(cd "$(dirname "$0")" && pwd)"
macos="$(cd "$benchmark/../.." && pwd)"
(
    cd "$macos"
    mkdir -p .build/task-assignment
    swiftc -package-name AgentS -swift-version 6 -enable-bare-slash-regex -o .build/task-assignment/benchmark \
        Sources/AgentSCore/*.swift "$benchmark/Benchmark.swift"
)
exec "$macos/.build/task-assignment/benchmark" "$benchmark" "$@"

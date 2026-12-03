#!/usr/bin/env python3
"""Summarize JSONL emitted by run.sh."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path, help="JSONL benchmark output")
parser.add_argument("--misses", action="store_true", help="Print each incorrect assignment")
args = parser.parse_args()

variants = defaultdict(list)
with args.results.open() as source:
    for line in source:
        row = json.loads(line)
        variants[row["variant"]].append(row)
if "production" not in variants:
    parser.error("results file contains no production trials")

first = variants["production"]
production = {(row["id"], row["pass"]): row["correct"] for row in first}
trials = set(production)
for name, rows in variants.items():
    if len(rows) != len(trials) or {(row["id"], row["pass"]) for row in rows} != trials:
        parser.error(f"unpaired or duplicate trials for {name}")
    status = Counter(row["status"] for row in rows)
    latency = sorted(row["milliseconds"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    raw = sum(row.get("model") in row["expected"] for row in rows)
    unreachable = sum(row["unreachable"] for row in rows)
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row["correct"])
    scores = ", ".join(f"{category} {sum(values)}/{len(values)}" for category, values in sorted(by_category.items()))
    print(f"{name}: {correct}/{len(rows)} assigned correctly, {raw}/{len(rows)} raw model correct, "
          f"{unreachable} unreachable assignments")
    print(f"  {status['timeout']} timeouts, {status['invalid']} invalid, {status['error']} errors, "
          f"p50 {median(latency):g} ms, p95 {latency[math.ceil(len(latency) * 0.95) - 1]} ms")
    print(f"  {scores}")
    if name != "production":
        changes = Counter(
            row["correct"] - production[(row["id"], row["pass"])]
            for row in rows
        )
        print(f"  vs production on matched trials: {changes[1]} fixed, {changes[-1]} regressed")
    if args.misses:
        for row in rows:
            if not row["correct"]:
                print(f"  {row['id']} pass {row['pass']}: {row['assigned']} "
                      f"({row['status']}) instead of {' or '.join(row['expected'])}")
fallback = sum(row["fallback"] in row["expected"] for row in first)
print(f"Rule-based fallback alone: {fallback}/{len(first)}")

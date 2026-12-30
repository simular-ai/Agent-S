#!/usr/bin/env python3
"""Mac wrapper microbenchmark with simulated AX and open. Requires Node 24+.
Run from app/macos with an optional baseline git revision. No real UI or model.
"""
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

source = Path("Sources/AgentSCore/MacAgent.swift")
base = sys.argv[1] if len(sys.argv) > 1 else "2398522"
original = subprocess.check_output(["git", "show", base + ":app/macos/" + str(source)], text=True)
mock = """
let value = 'initial'
const ariaRoleToString = role => role
const Machine = {local: () => ({foregroundApp: () => ({pid: 11, windows: () => []})})}
const Window = {allForPid: () => []}
const AccessibilityTree = {fromForeground: () => ({
  windowId: 11, windowTitle: 'Fixture',
  snapshot: () => ({role: 'button', name: value, refId: 1}),
  activate: () => value = 'clicked',
  setValue: (_, text) => value = text
})}
AccessibilityTree.fromInstance = AccessibilityTree.fromForeground
"""


def extract(code, name):
    return code.split('let ' + name + ' = #"""\n')[1].split('\n"""#')[0]


def executable(path, script):
    path.write_text("#!/bin/bash\n" + script)
    path.chmod(0o700)


def measure(folder, code, updated):
    wrapper = folder / "mac"
    tool = extract(code, "macTool")
    if "__APP_CONTENTS__" in tool:
        tool = tool.replace("__APP_CONTENTS__", shlex.quote(str(folder)))
        (folder / "Helpers").mkdir()
        (folder / "Helpers/node").symlink_to(shutil.which("node"))
        target = folder / "Resources/MacRuntime/mac-ui.mts"
        target.parent.mkdir(parents=True)
        script = Path("MacRuntime/mac-ui.mts").read_text()
    else:
        target = folder / "mac-ui.mts"
        script = extract(code, "macUIScript")
    wrapper.write_text(tool)
    target.write_text(mock + script.split("from '@simular-ai/simulang-js'")[1])
    executable(folder / "open", "exit 0")
    executable(folder / "simulang", 'shift; exec node "$@"')
    timing = folder / "timing"
    env = dict(HOME=str(folder), PATH=str(folder) + ":" + os.environ["PATH"],
               AGENT_S_TURN="bench", AGENT_S_LOCK_TIMING=str(timing))

    def run(*args):
        return subprocess.check_output(["/bin/bash", wrapper, *args], env=env, text=True)

    for name, count in [("open", 1), ("type", 1), ("click", 20)]:
        samples = []
        for _ in range(3):
            start = time.monotonic()
            for _ in range(count):
                if name == "open":
                    run("open", "Fixture")
                else:
                    args = ["1", "sample"] if name == "type" else ["1"]
                    if updated:
                        result = run(name, "--changes", *args)
                        assert ("sample" if name == "type" else "clicked") in result, result
                    else:
                        run(name, *args)
                        run("tree")
            samples.append((time.monotonic() - start) * 1000 / count)
        if updated:
            assert float(timing.read_text()) >= 0
        print("candidate" if updated else "baseline", name, round(statistics.median(samples), 1), "ms/step", flush=True)


with tempfile.TemporaryDirectory() as directory:
    measure(Path(directory), original, False)
with tempfile.TemporaryDirectory() as directory:
    measure(Path(directory), source.read_text(), True)

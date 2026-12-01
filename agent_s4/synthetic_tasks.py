"""Opt-in synthetic task overlay, separate from the pinned official checkout."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

ROOT_ENV = "OSWORLD_SYNTHETIC_ROOT"
# The paper's 30 tasks (the 2026-10-26 package): s_005 s_008 s_017 s_019 s_029
# were dropped and s_032 to s_036 added (there is no s_031).
IDS = [f"s_{i:03d}" for i in range(1, 37) if i not in {5, 8, 17, 19, 29, 31}]


def validate_package(root: Path) -> dict:
    root = root.resolve()
    manifest = json.loads(
        (
            root / "evaluation_examples/synthetic_assets/PACKAGE_MANIFEST.json"
        ).read_text()
    )
    if (
        manifest.get("kind") != "cues-synthetic-json-v1"
        or manifest.get("task_count") != 30
    ):
        raise ValueError("Expected the 30-task synthetic package")
    if sorted(item["id"] for item in manifest["tasks"]) != IDS:
        raise ValueError(
            "Synthetic manifest must contain exactly the 30 task IDs in IDS"
        )
    for relative, expected in manifest["files_sha256"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or invalid package path: {relative}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Synthetic package hash mismatch: {relative}")
    for item in manifest["tasks"]:
        task = json.loads((root / item["json_path"]).read_text())
        if (
            task.get("id") != item["id"]
            or task.get("verification") != "dummy_constant_zero"
        ):
            raise ValueError(
                f"Invalid synthetic identity/score semantics: {item['id']}"
            )
        evaluator = task["evaluator"]
        if (
            evaluator["func"] != "literal_match"
            or evaluator["result"]
            != {"type": "rule", "rules": "SYNTHETIC_TASK_NOT_GRADED"}
            or evaluator["expected"]
            != {"type": "rule", "rules": "DUMMY_PLACEHOLDER_ALWAYS_ZERO"}
        ):
            raise ValueError(f"Unexpected dummy evaluator: {item['id']}")
        resolve_assets(task["config"], root)
    return manifest


def resolve_assets(value, root: Path):
    """Resolve coordinator-side downloads/state files independent of eval cwd."""
    if isinstance(value, str) and value.startswith(
        "evaluation_examples/synthetic_assets/"
    ):
        path = (root / value).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Missing or invalid synthetic asset: {value}")
        return str(path)
    if isinstance(value, list):
        return [resolve_assets(v, root) for v in value]
    if isinstance(value, dict):
        return {k: resolve_assets(v, root) for k, v in value.items()}
    return value


def extend_task_index(index: dict[str, str]) -> None:
    configured = os.environ.get(ROOT_ENV)
    if not configured:
        return
    root = Path(configured).resolve()
    manifest = validate_package(root)
    if not manifest.get("website_configuration", {}).get("configured"):
        raise ValueError(
            "Run prepare_osworld_synthetic.py to configure website origins first"
        )
    for item in manifest["tasks"]:
        task_id = item["id"]
        if task_id in index:
            raise ValueError(
                f"Synthetic task ID collides with existing task: {task_id}"
            )
        index[task_id] = str(root / item["json_path"])


def prepare_loaded_task(task: dict, task_path: str) -> dict:
    if task.get("verification") != "dummy_constant_zero":
        return task
    root = Path(task_path).resolve().parents[3]
    task["config"] = resolve_assets(task["config"], root)
    prepared = SyntheticTask(task)
    prepared.package_root = root
    return prepared


# ---------------------------------------------------------------------------
# Per-task verifiers (data/osworld_synthetic_30/verifiers/<id>.py)
# ---------------------------------------------------------------------------
# The package JSONs keep their constant-zero placeholder evaluator, so
# validate_package and every earlier run stay as they were. A verifier module,
# when present, scores the VM end state instead; SHADOW_EVOL_SYNTHETIC_VERIFIERS=0
# restores the placeholder result for runs that must keep the old semantics.

VERIFIERS_ENV = "SHADOW_EVOL_SYNTHETIC_VERIFIERS"
VERIFIERS_DIRNAME = "verifiers"


def verifiers_enabled() -> bool:
    return os.environ.get(VERIFIERS_ENV, "1").strip().lower() not in {"0", "false", "no", "off"}


_VERIFIER_LOCK = threading.Lock()


def _verifier_package(vdir: Path) -> str:
    """Register ``verifiers/`` under a package name unique to its directory.

    Not ``verifiers``: that is also a PyPI package, which would win the import
    if it is installed, and a second package root in the same process would get
    the first root's cached modules.
    """
    import importlib.util
    import sys

    name = "s4_synthetic_verifiers_" + hashlib.sha1(str(vdir).encode()).hexdigest()[:12]
    if name not in sys.modules:
        init = vdir / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            name, init if init.is_file() else None, submodule_search_locations=[str(vdir)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        if init.is_file():
            spec.loader.exec_module(module)
    return name


def load_verifier(root: Path, task_id: str):
    """Load ``verifiers/<task_id>.py`` from the package root by file path, or None if absent.

    The modules import their shared helper as ``from . import _common`` or
    ``from verifiers import _common``. Both resolve to this root's helper: the
    module loads inside a per-directory package, and ``verifiers`` points at that
    package only while the module executes, then is restored.
    """
    import importlib
    import importlib.util
    import sys

    vdir = (Path(root) / VERIFIERS_DIRNAME).resolve()
    path = vdir / f"{task_id}.py"
    if not path.is_file():
        return None
    with _VERIFIER_LOCK:
        package = _verifier_package(vdir)
        name = f"{package}.{task_id}"
        if name in sys.modules:
            return sys.modules[name]
        missing = object()
        saved = sys.modules.get(VERIFIERS_DIRNAME, missing)
        sys.modules[VERIFIERS_DIRNAME] = sys.modules[package]
        try:
            if (vdir / "_common.py").is_file():
                sys.modules[package]._common = importlib.import_module(f"{package}._common")
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                del sys.modules[name]
                raise
        finally:
            if saved is missing:
                sys.modules.pop(VERIFIERS_DIRNAME, None)
            else:
                sys.modules[VERIFIERS_DIRNAME] = saved
        return module


def _verifier_result(score: float, reason: str, task_id: str | None, **extra) -> dict:
    out = {"score": score, "reason": reason, "checks": [], "verifier": task_id}
    out.update(extra)
    return out


def run_verifier(env, task: dict, root: Path) -> dict:
    """Score a synthetic task's end state with its verifier. Never raises."""
    task_id = str(task.get("id", "?"))
    if not verifiers_enabled():
        return _verifier_result(0.0, "verifiers disabled", None)
    try:
        module = load_verifier(root, task_id)
    except Exception as exc:  # noqa: BLE001 - a broken verifier must not become an infra failure
        return _verifier_result(0.0, f"verifier import failed: {type(exc).__name__}: {exc}"[:400],
                                task_id, verifier_error=True)
    if module is None:
        return _verifier_result(0.0, "no verifier", None)
    try:
        out = module.evaluate(env, dict(task))
    except Exception as exc:  # noqa: BLE001
        return _verifier_result(0.0, f"verifier error: {type(exc).__name__}: {exc}"[:400],
                                task_id, verifier_error=True)
    if not isinstance(out, dict) or "score" not in out:
        return _verifier_result(0.0, f"verifier returned {type(out).__name__}", task_id, verifier_error=True)
    try:
        score = float(out["score"])
    except (TypeError, ValueError):
        score = 0.0
    if score != score:  # NaN
        score = 0.0
    result = dict(out)
    result["score"] = max(0.0, min(1.0, score))
    result.setdefault("reason", "")
    result.setdefault("checks", [])
    result["verifier"] = task_id
    return result


def checked_guest_execute(controller, command: list[str]) -> None:
    """Honor the package's check=True instead of silently ignoring exit status."""
    import requests

    response = requests.post(
        controller.http_server + "/setup/execute",
        json={"command": command, "shell": False, "timeout": 120},
        timeout=150,
    )
    response.raise_for_status()
    result = response.json()
    if result.get("returncode") != 0:
        raise RuntimeError(
            f"Synthetic setup command failed (exit={result.get('returncode')}): "
            f"{result.get('error', '')[:1500]}"
        )


def set_guest_utc(controller) -> None:
    """Put the guest OS on UTC. Must run before Chrome starts.

    An already-running Chrome keeps the timezone it was launched with, so
    changing the OS underneath it leaves ``Date`` on the old offset.
    """
    checked_guest_execute(
        controller,
        [
            "python3",
            "-c",
            'import subprocess,sys; subprocess.run(["sudo","-S","timedatectl","set-timezone","Etc/UTC"], '
            'input=sys.argv[1]+"\\n", text=True, capture_output=True, check=True)',
            controller.client_password,
        ],
    )


def verify_browser_utc(controller) -> None:
    """Confirm Chrome itself is on UTC before any timed state is seeded."""
    import time
    from playwright.sync_api import sync_playwright

    # Verify a new blank page before any timed website state is seeded;
    # never reload an active checkout timer.
    with sync_playwright() as playwright:
        # socat accepts on 9222 as soon as it starts, so an early connect is
        # answered and then dropped ("socket hang up") until Chrome itself
        # binds 1337. Retry on the same cadence as _chrome_open_tabs_setup.
        endpoint = f"http://{controller.vm_ip}:{controller.chromium_port}"
        for attempt in range(15):
            try:
                browser = playwright.chromium.connect_over_cdp(endpoint)
                break
            except Exception:
                if attempt == 14:
                    raise
                time.sleep(5)
        page = browser.contexts[0].new_page()
        try:
            for _ in range(20):
                timezone = page.evaluate(
                    "Intl.DateTimeFormat().resolvedOptions().timeZone"
                )
                offset = page.evaluate(
                    'new Date("2026-10-21T12:00:00Z").getTimezoneOffset()'
                )
                if timezone in {"UTC", "Etc/UTC", "Etc/GMT", "GMT"} and offset == 0:
                    return
                time.sleep(0.5)
            raise RuntimeError(
                f"Synthetic task requires browser UTC; found {timezone}, offset={offset}"
            )
        finally:
            page.close()


class SyntheticTask(dict):
    """Use V2's custom setup hook; score with the task's verifier when one exists.

    ``package_root`` is set by prepare_loaded_task. desktop_env sees the
    ``evaluate`` method and calls it with the live environment instead of the
    placeholder evaluator in the JSON.
    """

    package_root: Path | None = None

    def evaluate(self, env):
        root = self.package_root
        if root is None:
            return _verifier_result(0.0, "no package root", None)
        return run_verifier(env, self, Path(root))

    def setup(self, controller, use_proxy=False):
        # Order is load-bearing: the guest clock must be UTC before Chrome
        # launches (a running Chrome keeps its original timezone), and the
        # browser must be confirmed on UTC before any timed state is seeded.
        needs_utc = self["id"] in {"s_020", "s_028"}
        if needs_utc:
            set_guest_utc(controller)
        for action in self["config"]:
            if needs_utc and action["type"] == WEB_SETUP_ACTION:
                verify_browser_utc(controller)
                needs_utc = False
            params = action["parameters"]
            if action["type"] == "execute" and params.get("check") is True:
                checked_guest_execute(controller, params["command"])
            else:
                if not controller.setup([action], use_proxy):
                    raise RuntimeError(f"Synthetic setup failed: {action['type']}")
        if needs_utc:
            raise RuntimeError(
                f"{self['id']} requires browser UTC but has no {WEB_SETUP_ACTION} step"
            )


# Chrome is not running in the guest image; the official V2 chrome tasks start
# it themselves before touching CDP. The imported synthetic package omitted
# these two steps, so every web task failed setup with ECONNREFUSED on 9222.
# Ports mirror the official tasks: Chrome listens on 1337, socat republishes it
# on the 9222 the security group and setup controller expect.
CHROME_LAUNCH_STEPS = [
    {
        "type": "launch",
        "parameters": {"command": ["google-chrome", "--remote-debugging-port=1337"]},
    },
    {
        "type": "launch",
        "parameters": {
            "command": ["socat", "tcp-listen:9222,fork", "tcp:localhost:1337"]
        },
    },
]
WEB_SETUP_ACTION = "chrome_open_tabs_with_state"


def _launch_commands(steps) -> list[list[str]]:
    return [
        step.get("parameters", {}).get("command")
        for step in steps
        if step.get("type") == "launch"
    ]


def ensure_chrome_launch(root: Path, apply: bool = True) -> list[str]:
    """Guarantee each web task starts Chrome before connecting over CDP.

    Returns the task IDs that were missing the launch steps. Idempotent: a
    package that already carries them is left byte-identical.
    """
    root = Path(root).resolve()
    manifest_path = root / "evaluation_examples/synthetic_assets/PACKAGE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    required = [step["parameters"]["command"] for step in CHROME_LAUNCH_STEPS]
    repaired: list[str] = []
    dirty = False
    for item in manifest["tasks"]:
        if not item["web"]:
            continue
        path = root / item["json_path"]
        task = json.loads(path.read_text())
        config = task["config"]
        indices = [
            i for i, step in enumerate(config) if step.get("type") == WEB_SETUP_ACTION
        ]
        if len(indices) != 1:
            raise ValueError(
                f"{item['id']}: expected exactly one {WEB_SETUP_ACTION} step, "
                f"found {len(indices)}"
            )
        index = indices[0]
        present = _launch_commands(config[:index])
        if all(command in present for command in required):
            if item["web_config_index"] != index:
                item["web_config_index"] = index
                dirty = True
            continue
        repaired.append(item["id"])
        if not apply:
            continue
        config[index:index] = json.loads(json.dumps(CHROME_LAUNCH_STEPS))
        item["web_config_index"] = index + len(CHROME_LAUNCH_STEPS)
        path.write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
        manifest["files_sha256"][str(path.relative_to(root))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        dirty = True
    if apply and dirty:
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        temporary.replace(manifest_path)
    return repaired

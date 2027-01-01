"""Optional per-action confirmation helpers for Agent-S CLI entry points.

Supports s1, s2, s2_5, and s3 CLIs so users can opt into reviewing each planned
desktop action before execution, skip an individual declined action, and decide
whether to continue or stop the session.
"""

from enum import Enum
import os
import platform
import shutil
import subprocess
from typing import Any, Callable, Mapping, Optional


class ActionDecision(str, Enum):
    """User decision for a single planned desktop action."""

    EXECUTE = "execute"
    SKIP = "skip"
    STOP = "stop"


def _normalize_text(value: str, max_length: int = 240) -> str:
    """Collapse whitespace and truncate a description to a concise single line."""
    compact = " ".join(value.split())
    if len(compact) <= max_length:
        return compact
    return compact[: max_length - 3].rstrip() + "..."


def summarize_planned_action(
    code: str,
    info: Optional[Mapping[str, Any]] = None,
    max_length: int = 240,
) -> str:
    """Return a concise description of the next planned desktop action."""
    if info:
        for key in ("action_description", "plan_code"):
            raw = info.get(key)
            if isinstance(raw, str) and raw.strip():
                return _normalize_text(raw, max_length=max_length)

        executor_plan = info.get("executor_plan")
        if isinstance(executor_plan, str) and executor_plan.strip():
            for line in executor_plan.splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("```"):
                    return _normalize_text(stripped, max_length=max_length)

    return _normalize_text(code or "(empty action)", max_length=max_length)


def _escape_applescript_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def show_permission_dialog(
    code: str,
    action_description: str = "",
    input_fn: Callable[[str], str] = input,
) -> bool:
    """Show a confirmation prompt and return True if the user approves execution."""
    summary = _normalize_text(action_description) if action_description else ""
    message = f"Do you want to execute this action?\n\n{code}"
    if summary:
        message = f"Do you want to execute this action?\n\n{summary}\n\n{code}"

    system = platform.system()
    if system == "Darwin" and shutil.which("osascript"):
        escaped = _escape_applescript_string(message)
        script = (
            f'display dialog "{escaped}" with title "Action Permission" '
            'buttons {"Cancel", "OK"} default button "OK" cancel button "Cancel"'
        )
        result = subprocess.run(
            ["osascript", "-e", script],
            check=False,
            capture_output=True,
        )
        return result.returncode == 0

    if (
        system == "Linux"
        and shutil.which("zenity")
        and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    ):
        result = subprocess.run(
            [
                "zenity",
                "--question",
                "--title=Action Permission",
                f"--text={message}",
                "--width=400",
                "--height=200",
            ],
            check=False,
            capture_output=True,
        )
        return result.returncode == 0

    try:
        answer = input_fn("Approve desktop action? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def confirm_desktop_action(
    code: str,
    info: Optional[Mapping[str, Any]] = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> ActionDecision:
    """Display the planned desktop action and ask whether to execute, skip, or stop."""
    description = summarize_planned_action(code, info)
    output_fn(f"\nPlanned desktop action: {description}")
    if description != _normalize_text(code):
        output_fn(f"Code: {code}")

    while True:
        try:
            choice = (
                input_fn(
                    "Execute this action? [y]es / [n]o (skip) / [q]uit session [n]: "
                )
                .strip()
                .lower()
            )
        except EOFError:
            output_fn("Action skipped (non-interactive input). Stopping session.")
            return ActionDecision.STOP

        if choice in {"y", "yes"}:
            return ActionDecision.EXECUTE

        if choice in {"q", "quit", "stop"}:
            output_fn("Action skipped. Stopping session.")
            return ActionDecision.STOP

        if choice in {"", "n", "no", "skip"}:
            output_fn("Action skipped (not executed).")
            try:
                cont = input_fn("Continue session? [Y/n]: ").strip().lower()
            except EOFError:
                output_fn("Stopping session.")
                return ActionDecision.STOP
            if cont in {"", "y", "yes"}:
                return ActionDecision.SKIP
            output_fn("Stopping session.")
            return ActionDecision.STOP

        output_fn("Please enter 'y' to execute, 'n' to skip, or 'q' to stop.")

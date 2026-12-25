"""Unit tests for optional per-action desktop confirmation in Agent-S CLIs."""

import importlib
import sys
import types
from unittest.mock import MagicMock, patch

from PIL import Image
import pytest

from gui_agents.cli_confirmation import (
    ActionDecision,
    confirm_desktop_action,
    show_permission_dialog,
    summarize_planned_action,
)


class TestSummarizePlannedAction:
    def test_prefers_action_description(self):
        info = {
            "action_description": "Click the Save button",
            "plan_code": "agent.click('Save')",
            "executor_plan": "Open file menu",
        }
        assert summarize_planned_action("pyautogui.click(10, 20)", info) == (
            "Click the Save button"
        )

    def test_uses_plan_code_when_no_action_description(self):
        info = {
            "plan_code": "agent.click('Submit')",
            "executor_plan": "Click Submit button",
        }
        assert summarize_planned_action("pyautogui.click(10, 20)", info) == (
            "agent.click('Submit')"
        )

    def test_extracts_first_non_fence_line_from_executor_plan(self):
        info = {"executor_plan": "\n```python\nClick the File menu\nSecond line"}
        assert summarize_planned_action("pyautogui.click(10, 20)", info) == (
            "Click the File menu"
        )

    def test_falls_back_to_code_and_truncates(self):
        long_code = "pyautogui.write('" + ("a" * 300) + "')"
        summary = summarize_planned_action(long_code, None, max_length=60)
        assert len(summary) <= 60
        assert summary.endswith("...")


class TestConfirmDesktopAction:
    def test_approve_executes_action(self):
        outputs = []
        decision = confirm_desktop_action(
            "pyautogui.click(100, 200)",
            {"plan_code": "agent.click('Save')"},
            input_fn=lambda _: "y",
            output_fn=outputs.append,
        )
        assert decision == ActionDecision.EXECUTE
        joined = "\n".join(outputs)
        assert "agent.click('Save')" in joined
        assert "pyautogui.click(100, 200)" in joined

    def test_decline_and_continue_skips_only_current_action(self):
        answers = iter(["n", "y"])
        outputs = []
        decision = confirm_desktop_action(
            "pyautogui.click(100, 200)",
            {"action_description": "Click Delete"},
            input_fn=lambda _: next(answers),
            output_fn=outputs.append,
        )
        assert decision == ActionDecision.SKIP
        assert any("skipped" in line.lower() for line in outputs)

    def test_empty_default_declines_safely_and_can_stop(self):
        answers = iter(["", "n"])
        outputs = []
        decision = confirm_desktop_action(
            "pyautogui.click(100, 200)",
            None,
            input_fn=lambda _: next(answers),
            output_fn=outputs.append,
        )
        assert decision == ActionDecision.STOP
        assert any("skipped" in line.lower() for line in outputs)

    def test_quit_stops_session_immediately(self):
        outputs = []
        decision = confirm_desktop_action(
            "pyautogui.click(100, 200)",
            None,
            input_fn=lambda _: "q",
            output_fn=outputs.append,
        )
        assert decision == ActionDecision.STOP
        assert any("stopping session" in line.lower() for line in outputs)

    def test_invalid_choice_reprompts(self):
        answers = iter(["maybe", "yes"])
        outputs = []
        decision = confirm_desktop_action(
            "pyautogui.click(100, 200)",
            None,
            input_fn=lambda _: next(answers),
            output_fn=outputs.append,
        )
        assert decision == ActionDecision.EXECUTE
        assert any("please enter" in line.lower() for line in outputs)

    def test_eof_stops_session_without_executing(self):
        def raise_eof(_prompt):
            raise EOFError

        outputs = []
        decision = confirm_desktop_action(
            "pyautogui.click(100, 200)",
            None,
            input_fn=raise_eof,
            output_fn=outputs.append,
        )
        assert decision == ActionDecision.STOP


class TestShowPermissionDialog:
    def test_darwin_uses_subprocess_and_escapes_quotes(self):
        completed = MagicMock(returncode=0)
        with (
            patch("gui_agents.cli_confirmation.platform.system", return_value="Darwin"),
            patch(
                "gui_agents.cli_confirmation.shutil.which",
                return_value="/usr/bin/osascript",
            ),
            patch(
                "gui_agents.cli_confirmation.subprocess.run", return_value=completed
            ) as run_mock,
        ):
            approved = show_permission_dialog('pyautogui.write("hi")', 'type "hi"')
        assert approved is True
        args = run_mock.call_args[0][0]
        assert args[0] == "osascript"
        assert '\\"hi\\"' in args[2]

    def test_linux_zenity_uses_subprocess_when_display_set(self):
        completed = MagicMock(returncode=1)
        with (
            patch("gui_agents.cli_confirmation.platform.system", return_value="Linux"),
            patch(
                "gui_agents.cli_confirmation.shutil.which",
                return_value="/usr/bin/zenity",
            ),
            patch.dict(
                "gui_agents.cli_confirmation.os.environ", {"DISPLAY": ":0"}, clear=False
            ),
            patch(
                "gui_agents.cli_confirmation.subprocess.run", return_value=completed
            ) as run_mock,
        ):
            approved = show_permission_dialog("pyautogui.click(1, 2)", "click button")
        assert approved is False
        assert run_mock.call_args[0][0][0] == "zenity"

    def test_windows_falls_back_to_terminal_prompt(self):
        with patch(
            "gui_agents.cli_confirmation.platform.system", return_value="Windows"
        ):
            assert (
                show_permission_dialog("pyautogui.click(1, 2)", input_fn=lambda _: "y")
                is True
            )
            assert (
                show_permission_dialog("pyautogui.click(1, 2)", input_fn=lambda _: "n")
                is False
            )


def _load_cli_module(module_name: str, monkeypatch, tmp_path):
    """Import a cli_app module with lightweight stubs for optional desktop deps."""
    monkeypatch.chdir(tmp_path)

    fake_pyautogui = types.ModuleType("pyautogui")
    fake_pyautogui.screenshot = lambda: Image.new("RGB", (10, 10), color="white")
    fake_pyautogui.size = lambda: (1920, 1080)
    monkeypatch.setitem(sys.modules, "pyautogui", fake_pyautogui)

    stub_modules = {
        "gui_agents.s1.core.AgentS": ("GraphSearchAgent", "UIAgent"),
        "gui_agents.s1.aci.WindowsOSACI": ("WindowsACI", "UIElement"),
        "gui_agents.s1.aci.LinuxOSACI": ("LinuxACI", "UIElement"),
        "gui_agents.s1.aci.MacOSACI": ("MacOSACI", "UIElement"),
        "gui_agents.s2.agents.grounding": ("OSWorldACI",),
        "gui_agents.s2.agents.agent_s": ("AgentS2",),
        "gui_agents.s2_5.agents.grounding": ("OSWorldACI",),
        "gui_agents.s2_5.agents.agent_s": ("AgentS2_5",),
        "gui_agents.s3.agents.grounding": ("OSWorldACI",),
        "gui_agents.s3.agents.agent_s": ("AgentS3",),
        "gui_agents.s3.utils.local_env": ("LocalEnv",),
    }
    for name, attrs in stub_modules.items():
        mod = types.ModuleType(name)
        for attr in attrs:
            if attr == "UIElement":
                cls = MagicMock()
                cls.systemWideElement.return_value = {}
                setattr(mod, attr, cls)
            else:
                setattr(mod, attr, MagicMock())
        monkeypatch.setitem(sys.modules, name, mod)

    sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)


@pytest.mark.parametrize(
    "module_name,needs_scale",
    [
        ("gui_agents.s1.cli_app", False),
        ("gui_agents.s2.cli_app", True),
        ("gui_agents.s2_5.cli_app", True),
        ("gui_agents.s3.cli_app", True),
    ],
)
class TestCliRunAgentConfirmation:
    def test_skip_then_execute_in_confirm_mode(
        self, module_name, needs_scale, monkeypatch, tmp_path
    ):
        cli_mod = _load_cli_module(module_name, monkeypatch, tmp_path)
        executed = []
        cli_mod._TEST_EXECUTED = executed

        agent = MagicMock()
        agent.predict.side_effect = [
            (
                {
                    "plan_code": "agent.click('Danger')",
                    "reflection": "",
                    "executor_plan": "step1",
                },
                ["_TEST_EXECUTED.append('step1')"],
            ),
            (
                {
                    "plan_code": "agent.click('Safe')",
                    "reflection": "",
                    "executor_plan": "step2",
                },
                ["_TEST_EXECUTED.append('step2')"],
            ),
            ({}, ["DONE"]),
        ]
        agent.update_episodic_memory.return_value = ""

        decisions = iter([ActionDecision.SKIP, ActionDecision.EXECUTE])
        monkeypatch.setattr(
            cli_mod, "confirm_desktop_action", lambda code, info: next(decisions)
        )
        monkeypatch.setattr(cli_mod.time, "sleep", lambda _s: None)
        monkeypatch.setattr(cli_mod.platform, "system", lambda: "Windows")

        if needs_scale:
            cli_mod.run_agent(agent, "test task", 10, 10, confirm_actions=True)
        else:
            cli_mod.run_agent(agent, "test task", confirm_actions=True)

        assert executed == ["step2"]
        assert agent.predict.call_count == 3

    def test_stop_decision_exits_loop_immediately(
        self, module_name, needs_scale, monkeypatch, tmp_path
    ):
        cli_mod = _load_cli_module(module_name, monkeypatch, tmp_path)
        executed = []
        cli_mod._TEST_EXECUTED = executed

        agent = MagicMock()
        agent.predict.side_effect = [
            (
                {"plan_code": "agent.click('Danger')"},
                ["_TEST_EXECUTED.append('step1')"],
            ),
            (
                {"plan_code": "agent.click('NeverReached')"},
                ["_TEST_EXECUTED.append('step2')"],
            ),
        ]

        monkeypatch.setattr(
            cli_mod, "confirm_desktop_action", lambda code, info: ActionDecision.STOP
        )
        monkeypatch.setattr(cli_mod.time, "sleep", lambda _s: None)
        monkeypatch.setattr(cli_mod.platform, "system", lambda: "Windows")

        if needs_scale:
            cli_mod.run_agent(agent, "test task", 10, 10, confirm_actions=True)
        else:
            cli_mod.run_agent(agent, "test task", confirm_actions=True)

        assert executed == []
        assert agent.predict.call_count == 1

    def test_default_mode_executes_without_prompting(
        self, module_name, needs_scale, monkeypatch, tmp_path
    ):
        cli_mod = _load_cli_module(module_name, monkeypatch, tmp_path)
        executed = []
        cli_mod._TEST_EXECUTED = executed

        agent = MagicMock()
        agent.predict.side_effect = [
            (
                {"reflection": "", "executor_plan": "step1"},
                ["_TEST_EXECUTED.append('auto')"],
            ),
            ({}, ["DONE"]),
        ]
        agent.update_episodic_memory.return_value = ""

        confirm_mock = MagicMock()
        monkeypatch.setattr(cli_mod, "confirm_desktop_action", confirm_mock)
        monkeypatch.setattr(cli_mod.time, "sleep", lambda _s: None)
        monkeypatch.setattr(cli_mod.platform, "system", lambda: "Windows")

        if needs_scale:
            cli_mod.run_agent(agent, "test task", 10, 10)
        else:
            cli_mod.run_agent(agent, "test task")

        assert executed == ["auto"]
        confirm_mock.assert_not_called()

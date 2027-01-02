"""Exercise S3 shortcut dispatch without sending desktop events."""

import sys
import unittest
from unittest.mock import Mock, patch

from gui_agents.s3.agents.grounding import OSWorldACI
from gui_agents.s3.utils.common_utils import create_pyautogui_code


class TestMacHotkeys(unittest.TestCase):
    def setUp(self):
        self.agent = OSWorldACI.__new__(OSWorldACI)
        self.agent.platform = "darwin"
        self.gui = Mock()
        supported = {"command", "ctrl", "shift", "s", "a", "g"}
        self.gui.isValidKey.side_effect = supported.__contains__
        modules = patch.dict(sys.modules, {"pyautogui": self.gui})
        modules.start()
        self.addCleanup(modules.stop)

    def run_action(self, action):
        exec(create_pyautogui_code(self.agent, action, {}), {})

    def test_command_aliases(self):
        for key in ("cmd", "CMD", "Cmd", "meta", "command"):
            with self.subTest(key=key):
                self.gui.reset_mock()
                self.run_action(f"agent.hotkey([{key!r}, 's'])")
                self.gui.hotkey.assert_called_once_with("command", "s")

    def test_multiple_modifiers(self):
        self.run_action("agent.hotkey(['Cmd', 'Shift', 'g'])")
        self.gui.hotkey.assert_called_once_with("command", "shift", "g")

    def test_hold_and_press_normalizes_before_key_down(self):
        self.run_action("agent.hold_and_press(['Cmd'], ['a'])")
        self.gui.keyDown.assert_called_once_with("command")
        self.gui.press.assert_called_once_with(["a"])
        self.gui.keyUp.assert_called_once_with("command")

    def test_invalid_key_rejects_whole_action(self):
        for action in (
            "agent.hotkey(['cmdd', 's'])",
            "agent.hotkey(['cmd', 'shift', 'unknown'])",
            "agent.hold_and_press(['ccmd'], ['s'])",
            "agent.hold_and_press(['cmd'], ['a', 'unknown'])",
        ):
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    self.run_action(action)
                self.gui.hotkey.assert_not_called()
                self.gui.keyDown.assert_not_called()
                self.gui.press.assert_not_called()
                self.gui.keyUp.assert_not_called()

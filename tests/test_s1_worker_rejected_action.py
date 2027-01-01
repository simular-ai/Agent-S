"""A rejected model action must become agent.wait(1.0) in the S1 worker, not raise."""

from unittest.mock import MagicMock, patch

import pytest

from gui_agents.s1.core.Worker import Worker
from gui_agents.s1.aci.ACI import ACI


class FakeACI(ACI):
    def __init__(self):
        self.notes = []
        self.index_out_of_range_flag = False

    def get_active_apps(self, obs):
        return []

    def get_top_app(self, obs):
        return None

    def linearize_and_annotate_tree(self, obs):
        return "tree"

    def wait(self, time):
        return f"WAIT:{time}"

    wait.is_agent_action = True


@pytest.mark.parametrize(
    "grounded",
    ["agent.wait(__import__('os').getpid())", "agent.not_an_action(1)"],
)
def test_rejected_action_becomes_wait(grounded):
    worker = object.__new__(Worker)
    worker.grounding_agent = FakeACI()
    worker.turn_count = 1
    worker.enable_reflection = False
    worker.use_subtask_experience = False
    worker.cost_this_turn = 0
    worker.planner_history = []
    worker.tree_inputs = []
    worker.screenshot_inputs = []
    worker.generator_agent = MagicMock(messages=[])
    plan = f"Grounded Action\n```python\n{grounded}\n```"
    with patch("gui_agents.s1.core.Worker.call_llm_safe", return_value=plan), patch(
        "gui_agents.s1.core.Worker.calculate_tokens", return_value=(0, 0)
    ):
        info, actions = worker.generate_next_action(
            "task", "q", "sub", "info", [], [], {"screenshot": b""}
        )
    assert actions == ["WAIT:1.0"]
    assert info["plan_code"] == "agent.wait(1.0)"

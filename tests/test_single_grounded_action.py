"""S1, S2 and S2.5 must reject a response holding more than one grounded action.

Running the first action and silently dropping the rest is the bug (#443):
the worker has to fall back to agent.wait(1.0), as it does for any rejected action.
"""

from unittest.mock import MagicMock, patch

import pytest

from gui_agents.s1.aci.ACI import ACI as S1ACI
from gui_agents.s1.core.Worker import Worker as S1Worker
from gui_agents.s1.utils import common_utils as s1_utils
from gui_agents.s2.agents.grounding import OSWorldACI as S2ACI
from gui_agents.s2.agents.worker import Worker as S2Worker
from gui_agents.s2.utils import common_utils as s2_utils
from gui_agents.s2_5.agents.grounding import OSWorldACI as S25ACI
from gui_agents.s2_5.agents.worker import Worker as S25Worker
from gui_agents.s2_5.utils import common_utils as s25_utils

TWO_BLOCKS = (
    '```python\nagent.click("Save", 1, "left")\n```\n'
    '```python\nagent.type(text="hi")\n```'
)
TWO_CALLS_ONE_BLOCK = (
    '```python\nagent.click("Save", 1, "left")\nagent.type(text="hi")\n```'
)
ACTION_THEN_COMMAND = '```python\nagent.click("Save", 1, "left")\nDONE\n```'
SEVERAL_ACTIONS = [TWO_BLOCKS, TWO_CALLS_ONE_BLOCK, ACTION_THEN_COMMAND]

ALL_UTILS = [s1_utils, s2_utils, s25_utils]


@pytest.mark.parametrize("utils", ALL_UTILS)
@pytest.mark.parametrize("response", SEVERAL_ACTIONS)
def test_parser_rejects_several_actions(utils, response):
    with pytest.raises(ValueError):
        utils.parse_single_code_from_string(response)


@pytest.mark.parametrize("utils", ALL_UTILS)
@pytest.mark.parametrize(
    "response, expected",
    [
        ("```python\nagent.wait(1.0)\n```", "agent.wait(1.0)"),
        ("```agent.wait(1.0)```", "agent.wait(1.0)"),
        # An action named inside a string argument is text, not a second action.
        (
            "```python\nagent.type(text=\"agent.click('Save')\")\n```",
            "agent.type(text=\"agent.click('Save')\")",
        ),
        ("```DONE```", "DONE"),
        ("DONE", "DONE"),
    ],
)
def test_parser_keeps_a_single_action(utils, response, expected):
    assert utils.parse_single_code_from_string(response) == expected


class FakeS1ACI(S1ACI):
    def __init__(self):
        self.notes = []
        self.index_out_of_range_flag = False
        self.calls = []

    def get_active_apps(self, obs):
        return []

    def get_top_app(self, obs):
        return None

    def linearize_and_annotate_tree(self, obs):
        return "tree"

    def click(self, element_id, num_clicks=1, button_type="left"):
        self.calls.append("click")
        return "CLICK"

    click.is_agent_action = True

    def type(self, text=""):
        self.calls.append("type")
        return "TYPE"

    type.is_agent_action = True

    def wait(self, time):
        return f"WAIT:{time}"

    wait.is_agent_action = True


def _run_s1(grounded):
    worker = object.__new__(S1Worker)
    worker.grounding_agent = FakeS1ACI()
    worker.turn_count = 1
    worker.enable_reflection = False
    worker.use_subtask_experience = False
    worker.cost_this_turn = 0
    worker.planner_history = []
    worker.tree_inputs = []
    worker.screenshot_inputs = []
    worker.generator_agent = MagicMock(messages=[])
    plan = f"(Grounded Action)\n{grounded}"
    with patch("gui_agents.s1.core.Worker.call_llm_safe", return_value=plan), patch(
        "gui_agents.s1.core.Worker.calculate_tokens", return_value=(0, 0)
    ):
        info, actions = worker.generate_next_action(
            "task", "q", "sub", "info", [], [], {"screenshot": b""}
        )
    return worker.grounding_agent, info, actions


def _fake_grounding(aci_cls):
    """A real ACI without its models: the test fails loudly if one is called."""
    agent = object.__new__(aci_cls)
    agent.notes = []
    agent.generate_coords = MagicMock(side_effect=AssertionError("grounding ran"))
    agent.click = MagicMock(side_effect=AssertionError("click ran"))
    agent.click.is_agent_action = True
    agent.type = MagicMock(side_effect=AssertionError("type ran"))
    agent.type.is_agent_action = True
    return agent


def _run_s2(grounded):
    worker = object.__new__(S2Worker)
    worker.grounding_agent = _fake_grounding(S2ACI)
    worker.turn_count = 1
    worker.enable_reflection = False
    worker.cost_this_turn = 0
    worker.planner_history = []
    worker.screenshot_inputs = []
    worker.max_trajector_length = 8
    worker.generator_agent = MagicMock(messages=[])
    worker.reflection_agent = MagicMock(messages=[])
    plan = f"(Grounded Action)\n{grounded}"
    with patch("gui_agents.s2.agents.worker.call_llm_safe", return_value=plan), patch(
        "gui_agents.s2.agents.worker.calculate_tokens", return_value=(0, 0)
    ):
        info, actions = worker.generate_next_action(
            "task", "q", "sub", "info", [], [], {"screenshot": b""}
        )
    return worker.grounding_agent, info, actions


def _run_s2_5(grounded):
    worker = object.__new__(S25Worker)
    worker.grounding_agent = _fake_grounding(S25ACI)
    worker.turn_count = 1
    worker.enable_reflection = False
    worker.temperature = 0.0
    worker.use_thinking = False
    worker.worker_history = []
    worker.screenshot_inputs = []
    worker.flush_messages = MagicMock()
    worker.generator_agent = MagicMock(messages=[])
    plan = f"(Grounded Action)\n{grounded}"
    with patch("gui_agents.s2_5.agents.worker.call_llm_safe", return_value=plan):
        info, actions = worker.generate_next_action("task", {"screenshot": b""})
    return worker.grounding_agent, info, actions


@pytest.mark.parametrize("response", SEVERAL_ACTIONS)
def test_s1_worker_waits_instead_of_running_the_first_action(response):
    agent, info, actions = _run_s1(response)
    assert actions == ["WAIT:1.0"]
    assert info["plan_code"] == "agent.wait(1.0)"
    assert agent.calls == []


def test_s1_worker_waits_when_there_is_no_code_block():
    _, info, actions = _run_s1("no fenced code here")
    assert actions == ["WAIT:1.0"]
    assert info["plan_code"] == "agent.wait(1.0)"


@pytest.mark.parametrize("run", [_run_s2, _run_s2_5])
@pytest.mark.parametrize("response", SEVERAL_ACTIONS)
def test_s2_workers_wait_instead_of_running_the_first_action(run, response):
    agent, info, actions = run(response)
    assert info["plan_code"] == "agent.wait(1.0)"
    assert actions == [agent.wait(1.0)]
    agent.generate_coords.assert_not_called()
    agent.click.assert_not_called()
    agent.type.assert_not_called()


@pytest.mark.parametrize("run", [_run_s1, _run_s2, _run_s2_5])
def test_workers_still_run_a_single_action(run):
    agent, info, actions = run("```python\nagent.wait(2.0)\n```")
    assert info["plan_code"] == "agent.wait(2.0)"
    assert actions == [agent.wait(2.0)]

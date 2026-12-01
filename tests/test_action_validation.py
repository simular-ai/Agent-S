"""The format validator must never run the action it checks."""

import pytest

from gui_agents.s3.utils.formatters import _valid_action_signature
from gui_agents.utils import dispatch_agent_action


class FakeAgent:
    def __init__(self):
        self.calls = []

    def click(self, element_description, num_clicks=1):
        self.calls.append(element_description)
        return "ok"

    click.is_agent_action = True

    def helper(self):
        self.calls.append("helper")


@pytest.mark.parametrize(
    "code, expected",
    [
        ('agent.click("button", num_clicks=2)', True),
        ('agent.click(__import__("os").system("x"))', False),
        ('agent.nope("x")', False),
        ("agent.helper()", False),
        ("agent.click()", False),
        ('agent.click(**{"element_description": "x"})', False),
        ('agent.click("a", num_clicks=1, num_clicks=2)', False),
    ],
)
def test_validator_never_calls_action(code, expected):
    agent = FakeAgent()
    assert _valid_action_signature(agent, code) is expected
    assert agent.calls == []


def test_dispatch_rejects_non_literal_args():
    agent = FakeAgent()
    with pytest.raises(ValueError):
        dispatch_agent_action(agent, 'agent.click(__import__("os").system("x"))')
    assert agent.calls == []

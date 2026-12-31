"""The format validator must never run the action it checks."""

import ast
from unittest.mock import Mock

import pytest

from gui_agents.s3.utils.formatters import _valid_action_signature
from gui_agents.s3.agents.grounding import OSWorldACI
from gui_agents.s3.agents.worker import Worker
from gui_agents.utils import dispatch_agent_action, parse_agent_action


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


def test_parse_rejects_non_string():
    with pytest.raises(ValueError):
        parse_agent_action(FakeAgent(), None)


def test_real_grounding_args_cannot_inject_code():
    aci = OSWorldACI.__new__(OSWorldACI)
    aci.platform = "linux"
    assert "time.sleep(1.5)" in dispatch_agent_action(aci, "agent.wait(1.5)")
    with pytest.raises(ValueError):
        dispatch_agent_action(aci, 'agent.wait("1); print(1); (0")')
    out = dispatch_agent_action(aci, "agent.switch_applications(\"x'); print(1); ('\")")
    names = {n.id for n in ast.walk(ast.parse(out)) if isinstance(n, ast.Name)}
    assert "print" not in names


@pytest.mark.parametrize(
    "code, expected",
    [
        ("agent.hotkey(None)", False),
        ("agent.hotkey(['ctrl', 'c'])", True),
        ('agent.hotkey("ctrl")', False),
        ('agent.scroll("pane", clicks="3")', True),  # int("3") is what grounding does
        ('agent.scroll("pane", clicks="abc")', False),
        ("agent.wait(None)", False),
        ('agent.wait("1.5")', True),
        ('agent.type(text="a", enter="yes")', False),
        ("agent.type(element_description=None, text='a')", True),
    ],
)
def test_validator_checks_argument_types(code, expected):
    agent = OSWorldACI.__new__(OSWorldACI)
    assert _valid_action_signature(agent, code) is expected


@pytest.mark.parametrize(
    "response, expected",
    [
        ('```python\nagent.type(text="""a\nb""")\n```', True),
        ('```python\nagent.click(\n    "btn",\n    num_clicks=2,\n)\n```', True),
        ('```python\nagent.click("a")\nagent.click("b")\n```', False),
        ('```python\nagent.click("a"); agent.click("b")\n```', False),
        ("```python\nx = 1\n```", False),
        ('```python\nagent.click("a"\n```', False),
    ],
)
def test_single_action_check_uses_ast(response, expected):
    from gui_agents.s3.utils.formatters import single_action_check

    assert single_action_check(response) is expected


@pytest.fixture
def worker(monkeypatch):
    worker = Worker.__new__(Worker)
    worker.grounding_agent = OSWorldACI.__new__(OSWorldACI)
    worker.grounding_agent.notes = []
    worker.generator_agent = Mock(messages=[], engine=Mock(model="test"))
    worker.turn_count = 1
    worker.enable_reflection = False
    worker.temperature = 0.0
    worker.use_thinking = False
    worker.worker_history = []
    worker.screenshot_inputs = []
    monkeypatch.setattr(worker, "flush_messages", Mock())
    monkeypatch.setattr("gui_agents.s3.utils.common_utils.time", Mock())
    return worker


def test_worker_waits_after_three_rejected_actions(worker):
    rejected = '```python\nagent.type(text="a", enter="yes")\n```'
    worker.generator_agent.get_response.return_value = rejected

    info, actions = worker.generate_next_action("Type a", {"screenshot": b""})

    assert worker.generator_agent.get_response.call_count == 3
    assert actions == ["import time; time.sleep(1.333)"]
    assert info["plan_code"].strip() == "agent.wait(1.333)"
    assert worker.worker_history == [info["plan"]]
    worker.generator_agent.add_message.assert_called_with(
        info["plan"], role="assistant"
    )
    assert rejected not in info["plan"]


@pytest.fixture
def highlight_worker(worker):
    worker.generator_agent.get_response.return_value = (
        '```python\nagent.highlight_text_span("First", "Last")\n```'
    )
    worker.grounding_agent.text_span_agent = Mock()
    worker.grounding_agent.get_ocr_elements = Mock(
        return_value=(
            "Word id\tText\n0\tFirst\n1\tLast\n",
            [
                dict(left=10, top=20, width=20, height=10),
                dict(left=40, top=20, width=30, height=10),
            ],
        )
    )
    return worker


def test_highlight_stops_at_invalid_start_id(highlight_worker):
    model = highlight_worker.grounding_agent.text_span_agent
    model.get_response.side_effect = ["No match", "1"]
    _, actions = highlight_worker.generate_next_action("Highlight", {"screenshot": b""})
    model.get_response.assert_called_once()
    assert actions == ["import time; time.sleep(1.333)"]


@pytest.mark.parametrize(
    "answer", ["", "NO_MATCH", "No match in row 1", "0 1", "-1", "0.1", "2"]
)
def test_highlight_waits_for_invalid_end_id(highlight_worker, answer):
    model = highlight_worker.grounding_agent.text_span_agent
    model.get_response.side_effect = ["0", answer]
    _, actions = highlight_worker.generate_next_action("Highlight", {"screenshot": b""})
    assert model.get_response.call_count == 2
    assert actions == ["import time; time.sleep(1.333)"]


@pytest.mark.parametrize(
    "answer",
    [
        "1",
        "Word ID: 1",
        "The word ID is 1.",
        "I ruled out 0.\n**1**",
        "<answer>1</answer>",
    ],
)
def test_highlight_accepts_zero_and_final_id(highlight_worker, answer):
    model = highlight_worker.grounding_agent.text_span_agent
    model.get_response.side_effect = ["0", answer]
    _, actions = highlight_worker.generate_next_action("Highlight", {"screenshot": b""})
    assert "moveTo(10, 25)" in actions[0]
    assert "dragTo(70, 25," in actions[0]


def test_highlight_skips_model_when_ocr_finds_no_words(highlight_worker):
    agent = highlight_worker.grounding_agent
    agent.get_ocr_elements.return_value = ("Word id\tText\n", [])
    agent.text_span_agent.get_response.return_value = "0"
    _, actions = highlight_worker.generate_next_action("Highlight", {"screenshot": b""})
    assert actions == ["import time; time.sleep(1.333)"]
    agent.text_span_agent.get_response.assert_not_called()


@pytest.mark.parametrize(
    "value",
    [str(10**400), '"1e400"', '"nan"'],
    ids=["integer-overflow", "float-string-overflow", "nan-string"],
)
def test_worker_retries_after_invalid_duration(worker, value):
    responses = iter(
        [f"```python\nagent.wait({value})\n```", "```python\nagent.wait(0.5)\n```"]
    )
    feedback = []

    def respond(*, messages, **kwargs):
        if messages:
            feedback.append(messages[-1]["content"][0]["text"])
        return next(responses)

    worker.generator_agent.get_response.side_effect = respond

    info, actions = worker.generate_next_action("Wait", {"screenshot": b""})

    assert worker.generator_agent.get_response.call_count == 2
    assert len(feedback) == 1
    assert "use valid parameters" in feedback[0]
    assert info["plan_code"].strip() == "agent.wait(0.5)"
    assert actions == ["import time; time.sleep(0.5)"]

"""Exercise S3 text selection without a desktop, Tesseract or a model server."""

from io import BytesIO
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from gui_agents.s3.agents import grounding
from gui_agents.s3.utils.common_utils import create_pyautogui_code


def make_agent():
    with patch.object(grounding, "LMMAgent"), patch.object(grounding, "CodeAgent"):
        agent = grounding.OSWorldACI(None, "linux", {}, {})
    agent.text_span_agent.get_response.return_value = "0"
    return agent


def screenshot(offset=0):
    output = BytesIO()
    Image.new("L", (100, 40), color=offset).save(output, format="PNG")
    return output.getvalue()


def word_boxes(image, output_type):
    offset = image.getpixel((0, 0))
    return {
        "text": ["First", "Last"],
        "block_num": [1, 1],
        "left": [10 + offset, 50 + offset],
        "top": [10, 20],
        "width": [30, 20],
        "height": [10, 10],
    }


@pytest.fixture
def ocr(monkeypatch):
    recognize = Mock(side_effect=word_boxes)
    monkeypatch.setattr(grounding.pytesseract, "image_to_data", recognize)
    return recognize


def test_highlight_shares_ocr_but_grounds_both_endpoints(ocr):
    agent = make_agent()
    model = agent.text_span_agent
    model.get_response.side_effect = ["0", "1"]
    obs = {"screenshot": screenshot()}
    command = create_pyautogui_code(
        agent, 'agent.highlight_text_span("First", "Last")', obs
    )

    assert "moveTo(10, 15)" in command
    assert "dragTo(70, 25," in command
    assert model.get_response.call_count == model.reset.call_count == 2
    start, first_image, end, last_image = model.add_message.call_args_list
    assert "FIRST" in start.args[0] and "Phrase: First" in start.args[0]
    assert "LAST" in end.args[0] and "Phrase: Last" in end.args[0]
    assert (
        first_image.kwargs["image_content"]
        == last_image.kwargs["image_content"]
        == obs["screenshot"]
    )
    ocr.assert_called_once()


def test_only_the_last_screenshot_is_reused_per_agent(ocr):
    agent = make_agent()
    frame = bytearray(screenshot())
    obs = {"screenshot": frame}
    assert agent.generate_text_coords("First", obs) == [25, 15]
    assert agent.generate_text_coords("First", {"screenshot": screenshot()}) == [25, 15]
    ocr.assert_called_once()

    frame[:] = screenshot(5)
    assert agent.generate_text_coords("First", obs) == [30, 15]
    frame[:] = screenshot()
    assert agent.generate_text_coords("First", obs) == [25, 15]
    assert ocr.call_count == 3
    assert make_agent().generate_text_coords("First", obs) == [25, 15]
    assert ocr.call_count == 4


def test_callers_can_edit_returned_words_without_changing_the_cache(ocr):
    agent = make_agent()
    frame = screenshot()
    for _ in range(3):
        table, words = agent.get_ocr_elements(frame)
        assert "0\tFirst" in table
        assert [word["left"] for word in words] == [10, 50]
        words[0]["left"] = 90
        words.pop()
    ocr.assert_called_once()


def test_changing_task_discards_ocr_but_another_step_keeps_it(ocr):
    agent = make_agent()
    obs = {"screenshot": screenshot()}
    for task, calls in [("Select text", 1), ("Select text", 1), ("Review text", 2)]:
        agent.set_task_instruction(task)
        agent.generate_text_coords("First", obs)
        assert ocr.call_count == calls
    assert agent.text_span_agent.get_response.call_count == 3


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("retry_offset", [0, 5])
def test_unsuccessful_ocr_discards_both_tables(ocr, empty, retry_offset):
    agent = make_agent()
    previous = {"screenshot": screenshot()}
    changed = {"screenshot": screenshot(5)}
    agent.generate_text_coords("First", previous)
    if empty:
        ocr.side_effect = [{"text": []}]
        assert agent.get_ocr_elements(changed["screenshot"])[1] == []
    else:
        ocr.side_effect = RuntimeError("OCR failed")
        with pytest.raises(RuntimeError, match="OCR failed"):
            agent.generate_text_coords("First", changed)
        agent.text_span_agent.get_response.assert_called_once()

    ocr.side_effect = word_boxes
    retry = {"screenshot": screenshot(retry_offset)}
    assert agent.generate_text_coords("First", retry) == [25 + retry_offset, 15]
    assert ocr.call_count == 3

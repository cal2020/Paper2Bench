"""From a model's reply to task_config.yaml and the public instruction.txt.

The model is a scripted reply; nothing here says how well a real model extracts.
"""
import pytest
import yaml

from paper2bench import instruction_generator
from paper2bench.instruction_generator import extract_yaml_from_pdf, render_instruction
from paper2bench.llm import ChatResponse

QUESTION = "Does a wider layer help?"
REPLY = '''task_id: widget
paper_type: novel_architecture
research_question: "Does a wider layer help?"
proposed_method:
  name: Widget
  summary: A layer with a gate.
  key_components:
    - gate
datasets:
  - name: QM9
    source: unknown
    description: Small molecules
constraints:
  - "Do NOT use web search"
'''


@pytest.fixture
def extract(monkeypatch):
    """Run the real extraction on one scripted reply, without a Hub lookup."""
    monkeypatch.setattr(instruction_generator, "extract_text_from_pdf", lambda *a, **k: "Paper text")

    def run(reply, question=QUESTION, paper_type="novel_architecture"):
        monkeypatch.setattr(instruction_generator, "chat", lambda **k: ChatResponse(reply))
        return extract_yaml_from_pdf("paper.pdf", question, "widget", paper_type=paper_type, validate_hf_loaders=False)
    return run


def test_a_faithful_reply_is_saved_as_the_model_wrote_it(extract):
    assert extract(REPLY) == REPLY.strip()


# -- the values the caller gave ------------------------------------------------------

def test_the_public_question_is_the_one_asked_not_the_models_rewording(extract):
    reworded = REPLY.replace("Does a wider layer help?", "Does a wider layer raise accuracy from 71.2% to 83.4%?")
    config = yaml.safe_load(extract(reworded))
    assert config["research_question"] == QUESTION
    instruction = render_instruction(config)
    assert f'"{QUESTION}"' in instruction and "83.4" not in instruction


@pytest.mark.parametrize("written", ["paper_type: llm_evaluation\n", "paper_type: Novel Architecture\n", "paper_type: [novel_architecture]\n", ""])
def test_the_template_follows_the_classified_type_not_the_models_echo(extract, written):
    config = yaml.safe_load(extract(REPLY.replace("paper_type: novel_architecture\n", written)))
    assert config["paper_type"] == "novel_architecture"
    assert "implement a proposed method from scratch" in render_instruction(config)


@pytest.mark.parametrize("line", ['research_question: "Does a wider layer help?"\n', "task_id: widget\n"])
def test_a_given_value_the_model_left_out_is_put_back(extract, line):
    config = yaml.safe_load(extract(REPLY.replace(line, "")))
    assert (config["task_id"], config["research_question"]) == ("widget", QUESTION)
    assert config["proposed_method"]["name"] == "Widget"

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


# -- replies that are not quite the YAML that was asked for ---------------------------

@pytest.mark.parametrize("before, after", [
    ("Here is the configuration:\n\n", ""), ("", "\n\nLet me know if you want changes."),
    ("Here is the configuration you asked for.\n\n", "\n\nNote: the paper reports a gain of 12%.\n")])
def test_words_around_the_fenced_block_are_not_part_of_the_config(extract, before, after):
    expected = yaml.safe_load(REPLY)
    assert yaml.safe_load(extract(f"{before}```yaml\n{REPLY}```{after}")) == expected


@pytest.mark.parametrize("written, meant", [
    ("Three parts: train, validation and test", "Three parts: train, validation and test"),
    ('"Questions "in the wild" from users"', 'Questions "in the wild" from users'),
    ('"QM9" molecules from "GDB-17"', '"QM9" molecules from "GDB-17"'),
    ("'The model's own answers'", "The model's own answers"),
    ("`qm9` as released", "`qm9` as released"),
    ("[CLS] token states", "[CLS] token states"),
    (r'"Energies with a $\lambda$ penalty"', r"Energies with a $\lambda$ penalty")])
def test_a_description_yaml_cannot_read_is_kept_as_text(extract, written, meant):
    reply = REPLY.replace("description: Small molecules", "description: " + written)
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(reply)
    config = yaml.safe_load(extract(reply))
    assert config["datasets"] == [{"name": "QM9", "source": "unknown", "description": meant}]


def test_repairing_one_line_leaves_loader_code_and_numbers_alone(extract):
    reply = REPLY.replace("    source: unknown\n    description: Small molecules\n", """\
    source: synthetic
    loader: |
      def make(n: int) -> dict:
          return {"a": 1}
    description: Two columns: a and b
budget_per_model: 250
""").replace("    - gate\n", "    - gate: opens and closes: twice\n    - `skip` path\n")
    config = yaml.safe_load(extract(reply))
    assert config["datasets"][0]["loader"] == 'def make(n: int) -> dict:\n    return {"a": 1}\n'
    assert config["datasets"][0]["description"] == "Two columns: a and b"
    assert config["budget_per_model"] == 250
    assert config["proposed_method"]["key_components"] == [{"gate": "opens and closes: twice"}, "`skip` path"]


def test_a_question_with_quotation_marks_does_not_end_the_run(extract):
    question = 'Do models "hallucinate" more?'
    config = yaml.safe_load(extract(REPLY.replace(QUESTION, question), question=question))
    assert config["research_question"] == question


@pytest.mark.parametrize("reply", ["models: [gpt-4o\ndatasets:\n  - name: QM9\n", "name: QM9\n\tsource: unknown\n"])
def test_a_reply_that_cannot_be_read_is_returned_for_hand_editing(extract, reply):
    assert extract(reply) == reply.strip()

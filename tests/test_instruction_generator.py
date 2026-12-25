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


# -- what the agent reads --------------------------------------------------------------

def lines(text, **fields):
    """The rendered instruction for a small YAML config, line by line."""
    return render_instruction({"research_question": QUESTION, **yaml.safe_load(text), **fields}).splitlines()


def test_one_value_where_a_list_belongs_is_one_line_not_one_per_letter():
    text = lines("""
paper_type: novel_architecture
proposed_method: {name: Widget, summary: A layer., key_components: gated layer}
baselines: ResNet
reference_implementation: PyTorch
references: Lee 2019
constraints: Do NOT use web search
""")
    for line in ("  - Component: gated layer", "- Baseline for comparison: ResNet", "- Reference hint: PyTorch",
                 "- Referenced but not loaded: Lee 2019", "- Do NOT use web search"):
        assert text.count(line) == 1, line
    assert not [line for line in text if line.startswith("-") and len(line) < 5]


def test_models_given_as_one_name_a_plain_list_or_entries_are_all_shown():
    for written in ("{api: gpt-4o, huggingface: org/small}", "{api: [gpt-4o], huggingface: [{name: org/small}]}"):
        text = lines(f"paper_type: llm_evaluation\nmodels: {written}")
        assert "- gpt-4o via API" in text and "- Load with HuggingFace: org/small" in text
    assert "- gpt-4o" in lines("paper_type: llm_evaluation\nmodels: [gpt-4o]")


@pytest.mark.parametrize("written", ["models:", "models: {api: , huggingface: }", "constraints:", "datasets:", "references: [~, '']",
                                     "budget_per_model:", "datasets: [{name: , description: , source: , loader: }]", "proposed_method:",
                                     "proposed_method: {name: Widget, summary: , key_components: }", "analytical_tools:", "baselines: [~]"])
@pytest.mark.parametrize("paper_type", ["llm_evaluation", "novel_architecture", "empirical_study"])
def test_an_empty_field_never_reaches_the_agent_as_none_or_a_blank_bullet(paper_type, written):
    text = lines(f"paper_type: {paper_type}\n{written}")
    assert not [line for line in text if "None" in line or line.strip() in {"-", "- :"} or line.endswith(": ")]
    assert any("web search" in line for line in text)


def test_datasets_given_as_names_or_as_one_entry_are_listed():
    assert "- MD17: MD17" in lines("paper_type: llm_evaluation\ndatasets: [QM9, MD17]")
    text = lines("paper_type: llm_evaluation\ndatasets: {name: QM9, source: unknown, description: Molecules}")
    assert "- QM9: Molecules  [loader unverified -- locate the data yourself]" in text


def test_a_list_item_yaml_read_as_a_mapping_is_shown_as_text():
    text = lines("""
paper_type: novel_architecture
proposed_method: {name: Widget, summary: A layer., key_components: [Gate: opens the layer]}
baselines: [{name: ResNet, description: A residual network}]
""")
    assert "  - Component: Gate: opens the layer" in text
    assert "- Baseline for comparison: ResNet: A residual network" in text


def test_a_method_without_a_name_keeps_its_summary():
    assert "- A widening rule for layers." in lines("paper_type: novel_architecture\nproposed_method: {summary: A widening rule for layers.}")
    assert "- SchNet" in lines("paper_type: novel_architecture\nproposed_method: SchNet")


def test_an_empty_method_does_not_hide_the_models():
    assert "- gpt-4o via API" in lines("paper_type: llm_evaluation\nproposed_method:\nmodels: {api: [gpt-4o]}")


def test_a_description_over_several_lines_stays_in_its_bullet():
    text = lines("paper_type: llm_evaluation\ndatasets:\n  - name: QM9\n    source: unknown\n    description: |\n      Molecules.\n      Up to 9 atoms.\n")
    assert "- QM9: Molecules. Up to 9 atoms.  [loader unverified -- locate the data yourself]" in text


def test_an_unknown_source_is_marked_unverified_however_it_is_written():
    text = lines("""
paper_type: llm_evaluation
datasets: [{name: QM9, source: Unknown, description: Molecules, loader: load_dataset("made/up")}]
""")
    assert "- QM9: Molecules  [loader unverified -- locate the data yourself]" in text
    assert not any("made/up" in line for line in text)


@pytest.mark.parametrize("hint", ["https://github.com/author/widget", "git@github.com:author/widget.git", "gitlab.com/author/widget",
                                  "Official code: bitbucket.org/author/widget", "hf.co/author/widget", "author/widget", "txie-93/cgcnn"])
def test_a_link_to_code_is_never_given_as_a_framework_hint(hint):
    text = lines("paper_type: novel_architecture\nproposed_method: {name: Widget, summary: A layer.}",
                 reference_implementation=[hint, "PyTorch", "TensorFlow/Keras", "PyTorch/XLA", "JAX/Flax", "C/C++"])
    assert [line for line in text if line.startswith("- Reference hint: ")] == [
        "- Reference hint: " + name for name in ("PyTorch", "TensorFlow/Keras", "PyTorch/XLA", "JAX/Flax", "C/C++")]


@pytest.mark.parametrize("template", ['Answer {research_question} as {"answer": 1}', "{research_question} {unknown}", "{research_question} {}", "{research_question} {"])
def test_a_template_with_a_stray_brace_says_so(tmp_path, template):
    path = tmp_path / "template.txt"
    path.write_text(template)
    with pytest.raises(ValueError, match=r"template.txt.*\{\{"):
        render_instruction({"research_question": QUESTION}, template_path=str(path))


def test_braces_in_the_paper_text_are_printed_as_they_are():
    text = lines("paper_type: llm_evaluation\ndatasets: [{name: 'Set {a, b}', source: unknown, description: 'uses {models_section}'}]")
    assert "- Set {a, b}: uses {models_section}  [loader unverified -- locate the data yourself]" in text


@pytest.mark.parametrize("config", [None, [], {}, {"research_question": None}, {"research_question": " "}])
def test_a_config_without_a_question_is_refused_in_plain_words(config):
    with pytest.raises(ValueError, match="research_question"):
        render_instruction(config)


# -- dataset checks ----------------------------------------------------------------------

class Missing(Exception):
    """Stands in for the Hub client's not-found error."""


@pytest.fixture
def hub(monkeypatch):
    """A scripted Hugging Face Hub: repository names that exist, and the names looked up."""
    import sys
    import types
    known, asked = set(), []

    class HfApi:
        def dataset_info(self, name):
            asked.append(name)
            if name not in known:
                raise Missing(name)

    package, utils = types.ModuleType("huggingface_hub"), types.ModuleType("huggingface_hub.utils")
    package.HfApi, package.utils, utils.RepositoryNotFoundError = HfApi, utils, Missing
    monkeypatch.setitem(sys.modules, "huggingface_hub", package)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    return types.SimpleNamespace(known=known, asked=asked)


def checked(entry):
    text = yaml.safe_dump({"research_question": QUESTION, "datasets": [entry]}, allow_unicode=True)
    return instruction_generator._validate_hf_loaders(text)


@pytest.mark.parametrize("loader", [None, 5, ["load_dataset('made/up')"]])
def test_a_hub_dataset_without_loader_text_does_not_end_the_run(hub, loader):
    entry = yaml.safe_load(checked({"name": "QM9", "source": "huggingface", "loader": loader}))["datasets"][0]
    assert entry["name"] == "QM9"


@pytest.mark.parametrize("function", ["resolve_unknown_datasets", "find_external_dataset_links"])
def test_a_dataset_name_yaml_read_as_a_number_does_not_end_the_run(hub, monkeypatch, function):
    monkeypatch.setattr(instruction_generator, "chat", lambda **k: ChatResponse("{}"))
    text = "datasets:\n  - name: 2048\n    source: unknown\n    description: [a, b]\n  - name: QM9\n    source: Unknown\n"
    assert yaml.safe_load(getattr(instruction_generator, function)(text))["datasets"][0]["name"] == 2048


def test_the_saved_config_keeps_its_own_script(hub):
    entry = {"name": "中文数据", "source": "local", "description": "Schrödinger operators"}
    assert "中文数据" in checked(entry) and "Schrödinger" in checked(entry)


def test_an_unreadable_reply_is_kept_under_a_local_only_profile():
    from paper2bench.runtime_config import runtime_scope
    profile = {"models": {"local": {"provider": "ollama", "model": "test", "hosting": "local_server", "locality_assurance": "operator_trusted"}},
               "roles": {"author": "local"}, "policy": {"data_egress": "local_only"}}
    with runtime_scope(profile):
        assert instruction_generator._validate_hf_loaders("models: [gpt-4o\n") == "models: [gpt-4o\n"


def test_the_module_can_be_run_as_a_script(tmp_path):
    """Its helpers must all exist before the command line starts."""
    import ast
    from pathlib import Path
    tree = ast.parse(Path(instruction_generator.__file__).read_text(encoding="utf-8"))
    guard = next(n for n, node in enumerate(tree.body) if isinstance(node, ast.If) and "__main__" in ast.dump(node.test))
    assert not [node.name for node in tree.body[guard:] if isinstance(node, ast.FunctionDef)]

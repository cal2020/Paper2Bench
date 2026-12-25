"""End-to-end SDK runs on fixed model replies, with the real extraction, rendering and checkpoints."""
import json
import os
from pathlib import Path

import pytest
import yaml

from paper2bench import api, instruction_generator, plan_generator, verify
from paper2bench.executors import DockerExecutor
from paper2bench.journal import JournalError, RunJournal
from paper2bench.llm import ChatResponse, ProviderError
from paper2bench.runtime_config import get_context

QUESTION = "Does the method work?"
CONFIG = {"task_id": "study", "paper_type": "empirical_study", "research_question": QUESTION,
          "analytical_tools": ["pandas"], "constraints": ["Do NOT use web search"],
          "datasets": [{"name": "Survey", "source": "local", "description": "answers"}]}
PROFILE = {"schema_version": 1, "profile": "fixture",
           "models": {"local": {"provider": "ollama", "model": "fixture-model", "hosting": "local_server",
                                "locality_assurance": "operator_trusted"}},
           "roles": {role: "local" for role in ("author", "reference", "agent", "judge")},
           "budgets": {pool: {"requests": 30, "input_tokens": 100000, "output_tokens": 100000}
                       for pool in ("authoring", "evaluation", "experiments")}}


class Executor:
    def preflight(self):
        return {"image_id": "sha256:" + "a" * 64}


class Author:
    """Answers each authoring call; ``extract`` and ``plan`` take a list of successive replies."""

    def __init__(self, monkeypatch, tmp_path):
        self.root, self.calls = tmp_path, []
        self.replies = {"extract": [yaml.safe_dump(CONFIG, sort_keys=False)], "plan": ["Reference plan"]}
        monkeypatch.setattr(api, "parse_paper_to_tree", lambda *a, **k: self.answer("parse", {"root": "question"}))
        monkeypatch.setattr(api, "classify_paper", lambda *a, **k: self.answer("classify", {"type": "empirical_study"}))
        for module, name in ((instruction_generator, "extract"), (plan_generator, "plan")):
            monkeypatch.setattr(module, "extract_text_from_pdf", lambda path: "paper text")
            monkeypatch.setattr(module, "chat", lambda name=name, **k: ChatResponse(self.answer(name, None)))

    def answer(self, name, value):
        self.calls.append(name)
        if name in self.replies:
            queue = self.replies[name]
            value = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(value, Exception):
            raise value
        if get_context():
            ledger = get_context().ledger
            ledger.settle(ledger.reserve("author", 10, 5), 4, 2)
        return value

    def run(self, name="paper.pdf", **options):
        pdf = self.root / name
        pdf.write_bytes(b"%PDF-fixture " + name.encode())
        return api.run(**{"pdf": pdf, "research_question": QUESTION, "output_dir": self.root / "out",
                          "model_runs_dir": self.root / "runs", "validate_hf_loaders": False, **options})

    def resume(self, **options):
        run = RunJournal(self.root / "runs").summaries()[-1]
        return api.resume_generation(run["id"], model_runs_dir=self.root / "runs", **options)


@pytest.fixture
def author(monkeypatch, tmp_path):
    return Author(monkeypatch, tmp_path)


@pytest.mark.parametrize("options", [
    {"paper_type": "novel-architecture"},
    {"verify": True, "eval_mode": "judge", "executor": Executor()},
    {"verify": True, "execution_options": {"timeout": 60}, "executor": Executor()},
    {"verify": True, "execution_options": {"timeout_seconds": 7200}, "executor": Executor()},
    # Less memory than the default workspace needs.
    {"verify": True, "execution_options": {"memory_bytes": 33554432}, "executor": Executor()},
    # The profile chooses the models, so this one would never be used.
    {"runtime_config": PROFILE, "model": "another-model"},
    # Nothing in this profile can act as the agent, the reference or the judge.
    {"runtime_config": {**PROFILE, "roles": {"author": "local"}}, "verify": True, "executor": Executor()},
])
def test_a_setting_that_cannot_work_is_refused_before_any_model_call(author, options):
    with pytest.raises(ValueError):
        author.run(**options)
    assert author.calls == []


@pytest.mark.parametrize("change", [{"research_question": "Is another thing true?"}, {"research_question": None},
                                    {"paper_type": "llm_evaluation"}, {"paper_type": None}, {"paper_type": ["survey"]},
                                    {"task_id": "other"}])
def test_the_draft_keeps_the_question_type_and_id_of_the_run(author, change):
    config = {key: value for key, value in {**CONFIG, **change}.items() if value is not None}
    author.replies["extract"] = [yaml.safe_dump(config, sort_keys=False)]
    result = author.run(task_id="study")
    saved = yaml.safe_load(result.config_path.read_text())
    for data in (result.config, saved):
        assert [data[key] for key in ("task_id", "paper_type", "research_question")] == ["study", "empirical_study", QUESTION]
    assert QUESTION in result.instruction
    assert result.instruction == instruction_generator.render_instruction(CONFIG)


def test_a_faithful_extraction_is_saved_exactly_as_written(author):
    text = "# Resources\n" + yaml.safe_dump(CONFIG, sort_keys=False).strip()
    author.replies["extract"] = [text]
    assert author.run(task_id="study").config_path.read_text() == text


UNUSABLE = {
    "not_yaml": "research_question: \"unclosed\ndatasets: [",
    "prose": "Sorry, I cannot do that.",
    "not_renderable": yaml.safe_dump({**CONFIG, "datasets": "a shape that cannot be rendered"}),
    "too_long_for_the_manifest": yaml.safe_dump({**CONFIG, "baselines": ["x" * 40000]}),
    "not_storable": yaml.safe_dump(CONFIG) + "note: !!set {a, b}\n",
}


@pytest.mark.parametrize("reply", UNUSABLE.values(), ids=UNUSABLE)
def test_an_unusable_extraction_can_be_resumed(author, monkeypatch, reply):
    render = instruction_generator.render_instruction

    def strict(config, **options):
        if isinstance(config["datasets"], str):
            raise AttributeError("'str' object has no attribute 'get'")
        return render(config, **options)

    monkeypatch.setattr(instruction_generator, "render_instruction", strict)
    author.replies["extract"].insert(0, reply)
    with pytest.raises(ValueError, match="task_config.yaml"):
        author.run(task_id="study", runtime_config=PROFILE)
    # The paid reply is kept for the user to look at.
    assert (author.root / "out/tasks/study/task_config.yaml").read_text() == reply.strip()
    result = author.resume()
    assert QUESTION in result.instruction
    assert author.calls == ["parse", "classify", "extract", "extract", "plan"]


def test_invalid_yaml_can_be_resumed_in_a_local_only_run_too(author):
    author.replies["extract"].insert(0, "research_question: \"unclosed\ndatasets: [")
    profile = {**PROFILE, "policy": {"data_egress": "local_only"}}
    with pytest.raises(ValueError, match="task_config.yaml"):
        author.run(task_id="study", runtime_config=profile, validate_hf_loaders=True)
    assert QUESTION in author.resume().instruction


@pytest.mark.parametrize("template", ['Answer as {"value": 1}: {research_question}', "{research_question} {model_list}",
                                      "{research_question} {", "{research_question} {0}"])
def test_a_template_that_cannot_be_filled_in_is_refused_before_any_model_call(author, template):
    path = author.root / "template.txt"
    path.write_text(template)
    with pytest.raises(ValueError, match="emplate"):
        author.run(template=path)
    assert author.calls == []


def test_a_template_with_every_placeholder_and_escaped_braces_works(author):
    path = author.root / "template.txt"
    path.write_text('{research_question} {models_section} {datasets_section} {budget_per_model:,} {constraints_section} {{"value": 1}}')
    assert author.run(template=path).instruction.endswith('1,000 - Do NOT use web search {"value": 1}')


def test_a_new_draft_does_not_keep_the_verdict_of_the_old_one(author, monkeypatch):
    monkeypatch.setattr(verify, "verify_instruction_gt", lambda *a, **k: {"pass": True, "f1": 95.0})
    first = author.run(task_id="study", verify=True, executor=Executor())
    verdict = first.instruction_gt_path.parent / "verify_results.json"
    assert json.loads(verdict.read_text())["pass"] is True
    author.replies["plan"] = ["Another plan"]
    second = author.run(task_id="study")
    assert "Another plan" in second.instruction_gt_path.read_text()
    assert second.verify_metrics is None and not verdict.exists()


def test_a_long_pdf_name_gives_a_valid_task_id(author):
    name = "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models - Wei et al 2022 "
    first, second = author.run(name + "v1.pdf"), author.run(name + "v2.pdf")
    assert first.task_id != second.task_id
    assert first.instruction_path.exists() and second.instruction_path.exists()


def test_papers_named_in_another_script_do_not_share_a_folder(author):
    first, second = author.run("論文.pdf"), author.run("研究.pdf")
    assert first.instruction_path != second.instruction_path


def test_a_short_pdf_name_still_gives_the_same_task_id(author):
    assert author.run("My Paper (2017).pdf").task_id == "my_paper_2017"


def test_a_request_the_provider_refused_can_be_resumed(author):
    author.replies["plan"].insert(0, ProviderError("rate_limit", "provider rate limit reached", retryable=True))
    with pytest.raises(ProviderError):
        author.run(task_id="study", runtime_config=PROFILE)
    assert "Reference plan" in author.resume().instruction_gt
    assert author.calls == ["parse", "classify", "extract", "plan", "plan"]


def test_a_request_with_an_unknown_outcome_is_still_not_repeated(author):
    author.replies["plan"].insert(0, ProviderError("timeout", "completion may be unknown", outcome_unknown=True))
    with pytest.raises(ProviderError):
        author.run(task_id="study", runtime_config=PROFILE)
    with pytest.raises(ValueError, match="unknown"):
        author.resume()
    assert author.calls == ["parse", "classify", "extract", "plan"]


def test_a_finished_run_resumed_from_another_folder_returns_paths_that_exist(author, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    author.run(task_id="study", output_dir="out", runtime_config=PROFILE)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    result = author.resume()
    paths = [result.tree_path, result.config_path, result.instruction_path, result.instruction_gt_path,
             Path(result.extras["task_manifest_path"])]
    assert [path.exists() for path in paths] == [True] * 5


@pytest.mark.parametrize("place", ["dataset", "top"])
def test_a_date_in_the_configuration_does_not_end_a_finished_run(author, place):
    config = yaml.safe_dump(CONFIG, sort_keys=False)
    config = config.replace("  source: local\n", "  source: local\n  revision: 2024-05-01\n") if place == "dataset" else config + "released: 2024-05-01\n"
    author.replies["extract"] = [config]
    result = author.run(task_id="study", runtime_config=PROFILE)
    assert "2024-05-01" in result.config_path.read_text()
    assert author.resume().config == result.config


def test_a_number_as_the_name_of_a_field_does_not_end_a_run(author):
    """JSON records sort names, and cannot sort a number among text."""
    config = {**CONFIG, "splits": {2019: 10, "later": [{5: "five", "six": 6}]}}
    author.replies["extract"] = [yaml.safe_dump(config, sort_keys=False)]
    result = author.run(runtime_config=PROFILE)
    assert yaml.safe_load(result.config_path.read_text())["splits"] == {"2019": 10, "later": [{"5": "five", "six": 6}]}


def test_a_resumed_run_is_verified_in_the_image_it_was_started_with(author, monkeypatch):
    monkeypatch.setattr(DockerExecutor, "preflight", lambda self: {"image_id": "sha256:" + "a" * 64})
    used = []
    monkeypatch.setattr(verify, "verify_instruction_gt", lambda *a, **k: used.append(k["executor"].image) or {"pass": False})
    author.replies["plan"].insert(0, ValueError("fixture failure before verification"))
    with pytest.raises(ValueError, match="fixture failure"):
        author.run(task_id="study", runtime_config=PROFILE, verify=True, executor=DockerExecutor(image="lab/science:1"))
    author.resume()
    assert used == ["lab/science:1"]


def test_a_resumed_run_asks_for_an_executor_it_cannot_build(author, monkeypatch):
    monkeypatch.setattr(verify, "verify_instruction_gt", lambda *a, **k: {"pass": False})
    author.replies["plan"].insert(0, ValueError("fixture failure before verification"))
    with pytest.raises(ValueError, match="fixture failure"):
        author.run(task_id="study", runtime_config=PROFILE, verify=True, executor=Executor())
    with pytest.raises(ValueError, match="caller-supplied executor"):
        author.resume()
    assert author.resume(executor=Executor()).verify_metrics == {"pass": False}


def test_a_stage_whose_result_cannot_be_saved_can_be_resumed(author, monkeypatch):
    # Half of a surrogate pair, as models return for a cut mathematical letter.
    trees = [{"root": "\ud835"}, {"root": "question"}]
    monkeypatch.setattr(api, "parse_paper_to_tree", lambda *a, **k: author.answer("parse", trees.pop(0)))
    with pytest.raises(ValueError):
        author.run(task_id="study", runtime_config=PROFILE)
    assert QUESTION in author.resume().instruction


def test_a_file_that_may_not_be_staged_is_named(author):
    data = author.root / "out/tasks/study/data"
    data.mkdir(parents=True)
    (data / ".DS_Store").write_bytes(b"finder")
    with pytest.raises(ValueError, match=r"\.DS_Store"):
        author.run(task_id="study", verify=True, executor=Executor())
    assert author.calls == []


def test_resuming_from_a_mistyped_folder_creates_nothing(author):
    author.run(runtime_config=PROFILE)
    [run] = RunJournal(author.root / "runs").summaries()
    with pytest.raises(JournalError, match="No run journal in .*rnus"):
        api.resume_generation(run["id"], model_runs_dir=author.root / "rnus")
    assert not (author.root / "rnus").exists()


def test_a_resume_that_is_refused_does_not_open_the_journal_for_writing(author, monkeypatch):
    author.run(runtime_config=PROFILE)
    (author.root / "paper.pdf").write_bytes(b"%PDF-another paper")
    run = RunJournal(author.root / "runs").summaries()[-1]
    monkeypatch.setattr(RunJournal, "_transaction", lambda self: pytest.fail("the journal was opened for writing"))
    with pytest.raises(JournalError, match="Source paper changed"):
        api.resume_generation(run["id"], model_runs_dir=author.root / "runs")

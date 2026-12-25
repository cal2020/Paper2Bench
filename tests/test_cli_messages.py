"""What a person sees when they use the command line, above all when they get something wrong.

No test here calls a model, Docker or a network service: each paid step is replaced by a recorder.
"""
import contextlib
import json
import os
import re
import shlex
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from paper2bench import __version__, api, cli  # api first: it binds the steps that the tests replace.
from paper2bench.bundles import atomic_json
from paper2bench.evidence import index_text
from paper2bench.instruction_generator import render_instruction
from paper2bench.journal import RunJournal

ROOT = Path(__file__).resolve().parents[1]
KNAPSACK = ROOT / "examples/tasks/knapsack/task_manifest.json"
CACHE = ROOT / "examples/tasks/cache-admission"
PAPER = ("--- Page 1 ---\nMethods\nWe train for 10 epochs with Adam at 0.001 on CIFAR-10.\n"
         "--- Page 2 ---\nResults\nAccuracy is 91 percent.\n")


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A folder with the usual files, one hosted key and no runtime profile."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PAPER2BENCH_RUNTIME_CONFIG", raising=False)
    monkeypatch.delenv("PAPER2BENCH_TRACEBACK", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "a-key-that-must-stay-hidden")
    for name, text in {"paper.pdf": "%PDF-1.4 synthetic", "notes.pdf": "plain text", "empty.pdf": "", "afile": "x",
                       "config.yaml": "research_question: Does it work?\npaper_type: empirical_study\n",
                       "broken.yaml": "a: [1, 2\nb: {", "list.yaml": "- a\n", "broken.json": '{"a": ', "list.json": "[1]",
                       "fields.json": "{}", "plan.txt": "Do it.\n"}.items():
        (tmp_path / name).write_text(text)
    (tmp_path / "folder").mkdir()
    return tmp_path


@pytest.fixture
def run(capsys):
    def call(*arguments):
        capsys.readouterr()
        try:
            code = cli.main([str(argument) for argument in arguments])
        except SystemExit as stopped:
            code = stopped.code
        shown = capsys.readouterr()
        return code or 0, shown.out, shown.err
    return call


@pytest.fixture
def paid(monkeypatch):
    """Replace every step that costs money or time, and record which ones were reached."""
    from paper2bench import benchmark_generator, downloader, executor_factory, paper_classifier, paper_spec, tree_parser, verify
    from paper2bench import instruction_generator, plan_generator
    calls = []

    def step(name, value):
        def recorded(*args, **kwargs):
            calls.append((name, kwargs))
            print(f"progress of {name}")
            return value
        return recorded

    monkeypatch.setattr(tree_parser, "parse_paper_to_tree", step("parse", {"root": "x"}))
    monkeypatch.setattr(paper_classifier, "classify_paper", step("classify", {"type": "empirical_study"}))
    monkeypatch.setattr(paper_spec, "extract_paper_spec", step("specextract", {"a": 1}))
    monkeypatch.setattr(benchmark_generator, "generate_variants", step("generate", [{"id": "v1", "instruction": "x"}]))
    monkeypatch.setattr(instruction_generator, "extract_yaml_from_pdf", step("extract", "research_question: Q\n"))
    monkeypatch.setattr(plan_generator, "generate_supplementary_plan", step("plan", "Plan"))
    monkeypatch.setattr(verify, "verify_instruction_gt", step("verify", {"pass": True, "eval_mode": "claim_f1", "f1": 90.0}))
    monkeypatch.setattr(downloader, "find_and_download", step("download", None))
    monkeypatch.setattr(executor_factory, "build_executor", lambda **options: type("Idle", (), {"preflight": lambda self: {}})())
    return calls


# -- commands shown in the documents -------------------------------------------------------

def documents():
    found = [ROOT / "README.md", ROOT / "IMPLEMENTATION.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "examples").rglob("*.md")]
    return sorted(path for path in found if path.is_file())


def shown_commands(text):
    """Every complete paper2bench command in the fenced blocks of a Markdown file, as an argument list."""
    for block in re.findall(r"^```[^\n]*\n(.*?)^```", text, re.M | re.S):
        for line in block.replace("\\\n", " ").splitlines():
            for part in line.split(" && "):
                match = re.match(r"\s*(?:\w+=\S+\s+)*(?:paper2bench|\S*python3? -m paper2bench)\s+(.*)", part)
                if match:
                    yield shlex.split(match[1], comments=True)


def test_every_documented_command_is_accepted():
    parser, seen = cli.build_parser(), 0
    for path in documents():
        for arguments in shown_commands(path.read_text(encoding="utf-8")):
            try:
                parser.parse_args(arguments)
            except SystemExit:
                pytest.fail(f"{path.relative_to(ROOT)} shows a command that is not accepted: paper2bench {shlex.join(arguments)}")
            seen += 1
    assert seen >= 35  # Guards the reader above: it must keep finding the commands.


def test_commands_named_in_prose_exist():
    commands = cli.build_parser().commands.choices
    for path in documents():
        for name, rest in re.findall(r"`paper2bench ([a-z][a-z-]*)([^`]*)`", path.read_text(encoding="utf-8")):
            assert name in commands, f"{path.relative_to(ROOT)} names an unknown command: {name}"
            known = {option for action in commands[name]._actions for option in action.option_strings}
            assert set(re.findall(r"(?<!\S)--[a-z-]+", rest)) <= known, f"{path.relative_to(ROOT)}: paper2bench {name}{rest}"


def test_the_examples_of_generate_do_not_share_a_folder():
    shown = [cli.build_parser().parse_args(words) for words in shown_commands((ROOT / "README.md").read_text(encoding="utf-8")) if words[0] == "generate"]
    assert len(shown) == len({Path(args.output_dir) for args in shown}) == 2  # A second run into one folder is refused.


def test_the_readme_uses_the_words_of_the_program(run):
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    [codes] = re.findall(r"Exit codes: .*", run("--help")[1])
    assert codes in readme and "`PAPER2BENCH_TRACEBACK=1`" in readme
    task = {"research_question": "Q", "datasets": [{"name": "D", "loader": "load()", "loader_checked": False}]}
    [label] = re.findall(r"(?m)^- D: D  (\[.*\])$", render_instruction(task))
    assert f"labelled `{label}`" in readme


# -- help and version ------------------------------------------------------------------------

def test_help_groups_every_command_once(run):
    code, out, _ = run("--help")
    assert code == 0 and out.index("Start here:") < out.index("  doctor") < out.index("Follow a recorded run:")
    for name in cli.build_parser().commands.choices:
        assert len(re.findall(rf"(?m)^  {name} +\S", out)) == 1, name
    assert "Other:" not in out  # A new command belongs in a group.


def test_a_command_without_a_group_is_still_listed(monkeypatch, run):
    monkeypatch.setattr(cli, "_GROUPS", cli._GROUPS[:-1])
    assert re.search(r"(?m)^Other:\n(?:  .*\n)*  status ", run("--help")[1])


@pytest.mark.parametrize("command", ["download", "run"])
def test_the_help_says_that_an_arxiv_id_or_address_will_do(run, command):
    assert "an arXiv ID or address" in " ".join(run(command, "--help")[1].split())
    assert "arXiv ID or address" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_version_and_module_entry_point():
    shown = subprocess.run([sys.executable, "-m", "paper2bench", "--version"], cwd=ROOT, capture_output=True, text=True)
    assert (shown.returncode, shown.stdout) == (0, f"paper2bench {__version__}\n")


def test_a_mistyped_command_suggests_the_right_one(run):
    code, out, err = run("statsu")
    assert code == 2 and not out and "did you mean 'status'?" in err and err.count("\n") == 1
    code, out, err = run()
    assert code == 2 and not out and "Start here:" in err


# -- ordinary mistakes -------------------------------------------------------------------------

@pytest.mark.parametrize("arguments, said", [
    ("parse nope.pdf", "nope.pdf does not exist"),
    ("parse folder", "folder is a folder"),
    ("parse empty.pdf", "empty.pdf is empty"),
    ("parse notes.pdf", "notes.pdf is not a PDF"),
    ("classify --pdf nope.pdf", "nope.pdf does not exist"),
    ("extract --pdf paper.pdf --research-question q --task-id t --tree nope.json -o o.yaml", "--tree nope.json does not exist"),
    ("render --config nope.yaml -o o.txt", "nope.yaml does not exist"),
    ("render --config list.yaml -o o.txt", "list.yaml must hold named fields, not a list"),
    ("render --config broken.yaml -o o.txt", "broken.yaml is not valid YAML (line 2, column 2"),
    ("render --config config.yaml --template nope.txt -o o.txt", "--template nope.txt does not exist"),
    ("render --config config.yaml -o folder", "folder is a folder"),
    ("render --config config.yaml -o afile/o.txt", "afile is not a folder"),
    ("plan --instruction nope.txt --pdf paper.pdf -o o.txt", "nope.txt does not exist"),
    ("verify --instruction-gt nope.txt --pdf paper.pdf", "nope.txt does not exist"),
    ("generate --spec broken.json --pdf paper.pdf", "broken.json is not valid JSON (line 1, column 7"),
    ("run --task-id t --pdf nope.pdf --research-question q", "nope.pdf does not exist"),
    ("run --task-id ../t --pdf paper.pdf --research-question q", "--task-id ../t must be a name"),
    ("run --task-id t --pdf paper.pdf", "--research-question is required"),
    ("run --task-id t --pdf paper.pdf --query q --research-question q", "not allowed with argument"),
    ("run --task-id t --research-question q", "--pdf --query is required"),
    ("run --task-id t --pdf paper.pdf --research-question q --max-repairs 1", "--max-repairs is only used together with --ground"),
    ("validate --task nope.json", "nope.json does not exist"),
    ("validate --task folder", "folder has no task_manifest.json"),
    ("validate --task broken.json", "broken.json: Invalid bounded JSON input: Expecting value: line 1 column 7"),
    (f"export --task {KNAPSACK} --audience candidate --output folder", "folder already exists"),
    ("execute --task nope.json", "nope.json does not exist"),
    ("index --pdf notes.pdf -o o.json", "notes.pdf is not a PDF"),
    ("select-context --index fields.json -o o.json", "fields.json: Unsupported evidence index schema"),
    ("check-draft --task folder -o o.json", "folder has no task_config.yaml"),
    ("build-task nope.yaml -o out", "nope.yaml does not exist"),
    ("build-task broken.yaml -o out", "broken.yaml is not valid YAML (line 2, column 2"),
    (f"validate-protocol --task {KNAPSACK} --protocol list.json", "list.json: a protocol must hold named fields"),
    (f"calibrate --records nope.json --judge-id j --protocol-sha256 {'0' * 64} -o o.json", "nope.json does not exist"),
    ("doctor --runtime-config nope.yaml", "--runtime-config nope.yaml does not exist"),
    ("doctor --runtime-config broken.yaml", "invalid runtime YAML (line 2, column 2"),
    ("status --run abc --runs-dir typo/runs", "typo/runs holds no recorded runs"),
    ("cancel --run abc --runs-dir typo/runs", "typo/runs holds no recorded runs"),
    ("resume --run abc --runs-dir typo/runs", "typo/runs holds no recorded runs"),
    ("reproduce --run abc --runs-dir typo/runs", "typo/runs holds no recorded runs"),
    ("reconcile --run abc --runs-dir typo/runs", "typo/runs holds no recorded runs"),
    ("parse paper.pdf --max-tokens -5", "1 or more, not '-5'"),
    ("parse paper.pdf --temperature nan", "from 0 to 2, not 'nan'"),
    ("parse paper.pdf --model ollama/llama3.2", "--model ollama/llama3.2 is not an OpenAI or Anthropic model"),
    ("parse paper.pdf --model qwen2.5:7b", "--runtime-config"),
    ("parse paper.pdf --model claude-x", "set ANTHROPIC_API_KEY"),
])
def test_a_mistake_is_one_line_with_exit_code_2_and_leaves_nothing_behind(place, run, paid, arguments, said):
    before = sorted(place.rglob("*"))
    code, out, err = run(*shlex.split(arguments))
    assert code == 2 and not out and err.count("\n") == 1 and err.startswith("paper2bench ")
    assert said in err and "Error" not in err and err.count("Expecting value") <= 1  # The place of a mistake is given once.
    assert sorted(place.rglob("*")) == before and not paid


@pytest.mark.parametrize("arguments", [
    "parse paper.pdf -o {bad}", "specextract --pdf paper.pdf -o {bad}", "generate --spec fields.json --pdf paper.pdf -o afile",
    "extract --pdf paper.pdf --research-question q --task-id t -o {bad}", "plan --instruction plan.txt --pdf paper.pdf -o {bad}",
    "verify --instruction-gt plan.txt --pdf paper.pdf -o {bad}", "classify --pdf paper.pdf -o {bad}",
    "run --task-id t --query q --research-question q --auto --output-dir afile"])
@pytest.mark.parametrize("bad", ["folder", "afile/out.json"])
def test_no_model_is_paid_when_the_result_cannot_be_saved(place, run, paid, arguments, bad):
    code, _, err = run(*shlex.split(arguments.format(bad=bad)))
    assert code == 2 and paid == [] and ("folder" in err)


def test_a_field_in_the_wrong_form_names_its_file(place, run):
    index = index_text(PAPER)
    citation = {"span_id": index["spans"][0]["id"], "quote": "10 epochs"}
    requirement = {"id": "r1", "kind": "hyperparameter", "text": "Train for 10 epochs", "status": "stated", "critical": True, "reason": "", "evidence": [citation]}
    (place / "draft").mkdir()
    for name, text in (("task_config.yaml", "research_question: Q\n"), ("instruction.txt", "Do it.\n"), ("instruction_gt.txt", "Do it.\n\n---\n\nTrain for 10 epochs.\n")):
        (place / "draft" / name).write_text(text)
    atomic_json(place / "index.json", index)
    base = ["check-draft", "--task", "draft", "--index", "index.json", "--requirements", "needs.json", "-o", "o.json"]
    for change in ({"kind": ["a"]}, {"evidence": 5}, {"evidence": [dict(citation, span_id=["a"])]}, {"status": {}}):
        atomic_json(place / "needs.json", {"requirements": [{**requirement, **change}]})
        code, _, err = run(*base)
        assert code == 2 and "--requirements needs.json" in err and "unexpected" not in err
    atomic_json(place / "needs.json", {"requirements": [requirement], "status": ["odd"]})
    assert run(*base)[0] == 1  # Not known to be complete, so the check stays inconclusive.
    (place / "runtime.yaml").write_text("models: {m: {provider: [ollama], model: x}}\nroles: {author: m}\n")
    code, _, err = run("doctor", "--runtime-config", "runtime.yaml")
    assert code == 2 and "--runtime-config runtime.yaml: provider must be openai" in err


def test_a_draft_is_not_judged_by_the_evidence_of_another_paper(place, run):
    index = index_text(PAPER)
    citation = {"span_id": index["spans"][0]["id"], "quote": "10 epochs"}
    requirement = {"id": "r1", "kind": "hyperparameter", "text": "Train for 10 epochs", "status": "stated", "critical": True, "reason": "", "evidence": [citation]}
    (place / "draft/grounding").mkdir(parents=True)
    for name, text in (("task_config.yaml", "research_question: Q\n"), ("instruction.txt", "Do it.\n"), ("instruction_gt.txt", "Do it.\n\n---\n\nTrain for 10 epochs.\n")):
        (place / "draft" / name).write_text(text)
    atomic_json(place / "draft/grounding/evidence_index.json", index)
    atomic_json(place / "draft/grounding/requirements.json", {"requirements": [requirement], "status": "complete"})
    atomic_json(place / "index.json", index)
    base = ["check-draft", "--task", "draft", "-o", "o.json"]
    # The manifest of an older or a hand-made draft may be missing, or may not name its paper.
    for manifest in (None, {}, {"source": {}}, {"source": None}, {"source": {"paper_sha256": index["source"]["sha256"]}}):
        if manifest is not None:
            atomic_json(place / "draft/task_manifest.json", manifest)
        assert "evidence is from another paper" not in run(*base)[2] and (place / "o.json").exists()
        (place / "o.json").unlink()
    atomic_json(place / "draft/task_manifest.json", {"source": {"paper_sha256": "b" * 64}})
    code, _, err = run(*base)
    assert code == 2 and "The saved evidence is from another paper; give --pdf" in err and not (place / "o.json").exists()
    assert "another paper" not in run(*base, "--index", "index.json")[2]  # Named by the person, so their choice.


def test_a_pdf_that_cannot_be_read_says_why(place, run, monkeypatch):
    from paper2bench.pdf_utils import PDFExtractionError
    for reason, said in (("encrypted_pdf", "paper.pdf cannot be read: it needs a password"), ("FileDataError", "paper.pdf cannot be read: it is damaged"),
                         ("ModuleNotFoundError", "pip install pymupdf"), (None, "paper.pdf holds no text")):
        def parse(data, limits):
            if reason:
                raise PDFExtractionError("PDF parser rejected the input: " + reason)
            return {"text": " ", "pages": 1}

        monkeypatch.setattr("paper2bench.pdf_utils._parse_in_worker", parse)
        for arguments in ("parse paper.pdf", "classify --pdf paper.pdf", "run --task-id t --pdf paper.pdf --research-question q"):
            code, _, err = run(*shlex.split(arguments))
            assert code == 2 and said in err.splitlines()[-1] and "sources" not in err.splitlines()[-1]


def test_a_stopped_model_server_is_not_a_wrong_model_name(place, run, monkeypatch):
    with contextlib.closing(socket.create_server(("127.0.0.1", 0))) as closed:
        address = f"http://127.0.0.1:{closed.getsockname()[1]}"
    (place / "runtime.yaml").write_text(json.dumps({
        "models": {"m": {"provider": "ollama", "model": "m", "endpoint": address}}, "roles": {"author": "m"},
        "budgets": {"authoring": {"requests": 5, "input_tokens": 100000, "output_tokens": 100000}}}))
    monkeypatch.setattr("paper2bench.tree_parser.extract_text_from_pdf", lambda path: "text")
    code, _, err = run("parse", "paper.pdf", "--runtime-config", "runtime.yaml")
    assert code == 2 and f"could not connect to {address}" in err and "nothing was sent" in err and "model name" not in err


def test_no_variant_replaces_another(place, run, monkeypatch):
    made = [{"id": "v1", "instruction": "first"}, {"id": "V1", "instruction": "second"}, {"id": "../out", "instruction": "third"}, {"id": "v4", "instruction": "fourth"}]
    monkeypatch.setattr("paper2bench.benchmark_generator.generate_variants", lambda *args, **options: made)
    base = ["generate", "--spec", "fields.json", "--pdf", "paper.pdf", "-o", "variants"]
    code, out, _ = run(*base)
    assert code == 1 and "2 of 4 instance(s) written" in out and "repeated ID, 'V1'" in out and "unusable ID, '../out'" in out
    assert {path.name: (path / "instruction.txt").read_text() for path in (place / "variants").iterdir() if path.is_dir()} == {"v1": "first", "v4": "fourth"}
    assert json.loads((place / "variants/instances.json").read_text()) == made and not (place / "out").exists()
    made[1:3] = []
    assert run(*base[:-1], "second")[0] == 0
    made.clear()
    assert run(*base[:-1], "third")[0] == 1


def test_variants_of_two_runs_never_share_a_folder(place, run, paid):
    base = ["generate", "--spec", "fields.json", "--pdf", "paper.pdf", "-o"]
    (place / "mine").mkdir()
    (place / "mine/notes.txt").write_text("written by a person")
    assert run(*base, "mine")[0] == 0 and [name for name, _ in paid] == ["generate"]
    (place / "mine/v1/review.txt").write_text("written by a person too")
    before = {path: path.read_bytes() for path in (place / "mine").rglob("*") if path.is_file()}
    for _ in ("with the list", "without it"):  # Moving only the list away leaves the old variants, so that is refused too.
        code, out, err = run(*base, "mine")
        assert code == 2 and not out and err.count("\n") == 1 and "mine holds variants of an earlier run" in err and "-o" in err
        assert [name for name, _ in paid] == ["generate"]  # Refused before the model is paid again.
        assert {path: path.read_bytes() for path in (place / "mine").rglob("*") if path.is_file()} == before
        if place / "mine/instances.json" in before:
            (place / "mine/instances.json").rename(place / "list.json")
            del before[place / "mine/instances.json"]
    (place / "list").mkdir()
    (place / "list/instances.json").write_text("[]")  # A run may leave a list and no folder.
    assert run(*base, "list")[0] == 2 and (place / "list/instances.json").read_text() == "[]"
    assert run(*base, "mine-2")[0] == 0


def test_a_variant_is_not_written_into_a_folder_that_a_person_made(place, run, paid):
    (place / "mine/v1").mkdir(parents=True)
    (place / "mine/v1/instruction.txt").write_text("written by a person")
    code, out, _ = run("generate", "--spec", "fields.json", "--pdf", "paper.pdf", "-o", "mine")
    assert code == 1 and "an already taken ID, 'v1'" in out and json.loads((place / "mine/instances.json").read_text())
    assert [(path.name, path.read_text()) for path in (place / "mine/v1").iterdir()] == [("instruction.txt", "written by a person")]


def test_an_input_is_never_overwritten(place, run, paid):
    for arguments in ("render --config config.yaml -o config.yaml", "render --config config.yaml -o ./folder/../config.yaml",
                      "plan --instruction plan.txt --pdf paper.pdf -o plan.txt", "parse paper.pdf -o paper.pdf"):
        code, _, err = run(*shlex.split(arguments))
        assert code == 2 and "would overwrite the input" in err
    assert (place / "config.yaml").read_text().startswith("research_question") and (place / "plan.txt").read_text() == "Do it.\n"
    assert run("render", "--config", "config.yaml", "-o", "new/instruction.txt")[0] == 0


def test_a_template_is_checked_before_the_steps_that_lead_up_to_it(place, run, paid):
    for text, said in (('{"a": 1} {research_question}', "is not one of"), ("{questoin}", "{questoin}"), ("{", "plain braces")):
        (place / "template.txt").write_text(text)
        for command in ("render --config config.yaml -o o.txt", "run --task-id t --pdf paper.pdf --research-question q"):
            code, _, err = run(*shlex.split(command), "--template", "template.txt")
            assert code == 2 and "--template template.txt" in err and "{{ and }}" in err and paid == []
    (place / "template.txt").write_text("{{plain}} {research_question} {budget_per_model:>5}")
    assert run("render", "--config", "config.yaml", "--template", "template.txt", "-o", "o.txt")[0] == 0
    assert (place / "o.txt").read_text() == "{plain} Does it work?  1000"


def test_a_mistyped_reference_file_is_not_scored_as_the_conclusion(place, run, paid):
    base = ["verify", "--instruction-gt", "plan.txt", "--pdf", "paper.pdf", "-o", "v.json", "--ground-truth"]
    for value in ("answers/refrence.txt", "refrence.txt", "~/gt", "my answers/gt.md"):
        code, _, err = run(*base, value)
        assert code == 2 and value in err and paid == []
    (place / "gt.txt").write_text(" From a file. \n")
    long_text = "A sentence about the result. " * 20  # Longer than a file name can be.
    for value, used in (("gt.txt", "From a file."), ("0.93", "0.93"), ("It works/fails by 3.5%.", "It works/fails by 3.5%."), (long_text, long_text)):
        paid.clear()
        assert run(*base, value)[0] == 0 and paid[0][1]["ground_truth"] == used


# -- models and keys -----------------------------------------------------------------------------

def test_a_missing_key_does_not_use_up_the_attempts_of_a_checkpoint(place, run, monkeypatch):
    atomic_json(place / "index.json", index_text(PAPER))
    arguments = ["evidence-extract", "--index", "index.json", "--checkpoint", "saved.json", "-o", "found.json"]
    monkeypatch.delenv("OPENAI_API_KEY")
    code, out, err = run(*arguments)
    assert code == 2 and not out and "set OPENAI_API_KEY" in err
    assert not (place / "saved.json").exists() and not (place / "found.json").exists()


def test_a_failed_extraction_says_so(place, run, monkeypatch):
    from paper2bench import llm
    from paper2bench.providers import ProviderError

    def refuse(**options):
        raise ProviderError("rate_limit", "provider rate limit reached")

    atomic_json(place / "index.json", index_text(PAPER))
    monkeypatch.setattr(llm, "chat", refuse)
    code, out, _ = run("evidence-extract", "--index", "index.json", "--checkpoint", "saved.json", "-o", "found.json")
    shown = json.loads(out)
    assert code == 1 and shown["status"] == "inconclusive" and shown["found"] == 0 and shown["failure_reasons"] == ["rate_limit"]


def test_a_key_is_never_shown_and_the_traceback_is_available(place, run, monkeypatch):
    def fail(args):
        raise KeyError("a-key-that-must-stay-hidden and sk-proj-abcdefghijklmnop1234")

    monkeypatch.setattr(cli, "dispatch", fail)
    code, out, err = run("doctor")
    assert code == 2 and not out and err.count("\n") == 1 and "unexpected KeyError in test_cli_messages.py line" in err
    monkeypatch.setenv("PAPER2BENCH_TRACEBACK", "1")
    traced = run("doctor")[2]
    assert "Traceback (most recent call last)" in traced and "PAPER2BENCH_TRACEBACK" not in err.replace("Set PAPER2BENCH_TRACEBACK=1", "")
    for text in (err, traced, run("doctor", "a-key-that-must-stay-hidden")[2], run("sk-proj-abcdefghijklmnop1234")[2]):
        assert "must-stay-hidden" not in text and "abcdefghijklmnop" not in text


# -- results, exit codes and pipes ------------------------------------------------------------------

@pytest.mark.parametrize("arguments", [
    "doctor", f"validate --task {KNAPSACK} --executable", f"export --task {KNAPSACK} --audience candidate --output out",
    "classify --pdf paper.pdf -o class.json", f"build-task {CACHE / 'task.yaml'} --paper {CACHE / 'paper.txt'} -o task",
    "select-context --index index.json -o context.json", "status --run {run}", "cancel --run {run}", "reconcile --run {run}"])
def test_stdout_holds_only_the_json_result(place, run, paid, arguments):
    atomic_json(place / "index.json", index_text(PAPER))
    run_id = RunJournal("runs").create({"kind": "scientific"})
    code, out, err = run(*shlex.split(arguments.format(run=run_id)))
    assert code == 0 and isinstance(json.loads(out), dict), err


@pytest.fixture
def drafted(place, paid, monkeypatch):
    """The core pipeline with simulated models. The returned mapping sets what verification reports."""
    metrics = {"pass": True, "eval_mode": "claim_f1", "f1": 90.0}

    def said(text, value):
        return lambda *args, **options: print(text) or value

    monkeypatch.setattr(api, "parse_paper_to_tree", said("Tokens -- input: 5", {"root": "x"}))
    monkeypatch.setattr(api, "extract_yaml_from_pdf", said("extracting", "research_question: Q\npaper_type: empirical_study\n"))
    monkeypatch.setattr(api, "generate_supplementary_plan", said("planning", "Plan"))
    monkeypatch.setattr("paper2bench.verify.verify_instruction_gt", lambda *args, **options: dict(metrics))
    return metrics


def test_run_prints_only_json_and_reports_a_failed_verification(run, drafted):
    base = ["run", "--task-id", "t", "--pdf", "paper.pdf", "--research-question", "q", "--paper-type", "empirical_study"]
    code, out, err = run(*base)
    assert code == 0 and json.loads(out)["task_id"] == "t" and "verify" not in json.loads(out)
    assert "Step 1" in err and "Tokens" in err
    assert run(*base, "--verify")[0] == 0
    drafted.update({"pass": False, "f1": 62.5})
    code, out, err = run(*base, "--verify")
    assert code == 1 and json.loads(out)["verify"]["f1"] == 62.5 and "F1=62.5% (FAIL)" in err


def test_a_draft_that_fails_its_check_exits_1_like_check_draft(run, drafted, monkeypatch):
    for status, code in (("clean", 0), ("findings", 1), ("inconclusive", 1)):
        original = type("Result", (), {"task_id": "t", "instruction_path": Path("i"), "instruction_gt_path": Path("g"), "verify_metrics": None,
                                       "extras": {"grounding": {"status": status, "files": {"report_markdown": "report.md"}}}})
        monkeypatch.setattr(api, "run", lambda **options: original)
        shown = run("run", "--task-id", "t", "--pdf", "paper.pdf", "--research-question", "q", "--ground")
        assert shown[0] == code and ("report.md" in shown[2]) == bool(code)


DRAFT = ("task_config.yaml", "instruction.txt", "instruction_gt.txt")


def texts(folder):
    return {name: (folder / name).read_text() for name in DRAFT if (folder / name).exists()}


@pytest.fixture(params=["one question", "split"])
def draft_again(request, place, run, paid, drafted, monkeypatch):
    """Draft the same task once more with other words from the model, or let one step fail."""
    from paper2bench import instruction_generator, plan_generator
    split = request.param == "split"
    monkeypatch.setattr("paper2bench.tree_parser.extract_rqs_from_tree", lambda tree, **options: [{"index": 1, "rq_text": "q", "subtree": {}}])
    folder = place / "output/tasks" / ("t_rq1" if split else "t")

    def go(constraint, plan):
        def step(value):
            def reply(*args, **options):
                if isinstance(value, Exception):
                    raise value
                return value
            return reply
        for module in (api, instruction_generator):
            monkeypatch.setattr(module, "extract_yaml_from_pdf", step(constraint if constraint.startswith("- ") else
                                f"research_question: q\npaper_type: empirical_study\nconstraints: [{constraint}]\n"))
        for module in (api, plan_generator):
            monkeypatch.setattr(module, "generate_supplementary_plan", step(plan))
        base = ["run", "--task-id", "t", "--pdf", "paper.pdf", "--paper-type", "empirical_study"]
        return run(*base, *(["--split-rqs"] if split else ["--research-question", "q"]))
    return folder, go


def test_a_second_run_keeps_the_draft_that_a_person_edited(draft_again):
    folder, go = draft_again
    assert go("one", "Plan one")[0] == 0 and not (folder / "earlier").exists()
    assert go("one", "Plan one")[0] == 0 and not (folder / "earlier").exists()  # The same words replace nothing.
    (folder / "instruction_gt.txt").write_text(texts(folder)["instruction_gt.txt"] + "Edited by hand.\n")
    edited = texts(folder)
    code, out, err = go("one", "Plan two")  # Only the plan differs, and still the three are kept together.
    assert code == 0 and texts(folder / "earlier/1") == edited and len(edited) == 3
    [line] = [line for line in err.splitlines() if "earlier" in line]
    assert str(Path("tasks") / folder.name / "earlier/1") in line and "earlier/1" not in out
    second = texts(folder)
    assert "Plan two" in second["instruction_gt.txt"] and go("three", "Plan three")[0] == 0
    assert texts(folder / "earlier/2") == second and texts(folder / "earlier/1") == edited
    assert sorted(path.name for path in (folder / "earlier").iterdir()) == ["1", "2"]


def test_a_failed_run_leaves_the_edited_draft_where_it_is(draft_again):
    folder, go = draft_again
    go("one", "Plan one")
    (folder / "task_config.yaml").write_text(texts(folder)["task_config.yaml"] + "# Edited by hand.\n")
    edited = texts(folder)
    code, out, err = go("- not a mapping", "Plan two")  # The model's text is saved beside the draft, not over it.
    assert code and texts(folder) == edited and not (folder / "earlier").exists()
    assert (folder / "task_config.unusable.yaml").read_text() == "- not a mapping" and "task_config.unusable.yaml" in out + err
    code, _, _ = go("two", ValueError("the plan failed"))
    assert code == 2 and texts(folder)["instruction_gt.txt"] == edited["instruction_gt.txt"] and texts(folder / "earlier/1") == edited


def test_a_stop_between_keeping_and_writing_loses_nothing(draft_again, monkeypatch):
    folder, go = draft_again
    go("one", "Plan one")
    (folder / "instruction_gt.txt").write_text("Edited by hand.\n")
    edited, real = texts(folder), Path.write_text

    def stop(path, *args, **options):
        if (folder / "earlier/1").exists() and path.name in DRAFT:
            raise KeyboardInterrupt
        return real(path, *args, **options)

    monkeypatch.setattr(Path, "write_text", stop)
    assert go("two", "Plan two")[0] == 130 and texts(folder) == texts(folder / "earlier/1") == edited
    monkeypatch.setattr(Path, "write_text", real)
    monkeypatch.setattr("os.rename", lambda *args: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    before = sorted(folder.rglob("*"))
    assert go("three", "Plan three")[0] == 2 and texts(folder) == edited and sorted(folder.rglob("*")) == before


def test_a_resumed_run_does_not_set_its_own_files_aside(place, run, drafted, monkeypatch):
    (place / "runtime.yaml").write_text(json.dumps({"models": {"m": {"provider": "ollama", "model": "m"}}, "roles": {"author": "m"}}))
    folder, plans = place / "output/tasks/t", ["Plan one"]

    def plan(*args, **options):
        if isinstance(plans[-1], Exception):
            raise plans[-1]
        return plans[-1]

    def go(*arguments):
        monkeypatch.setattr(api, "extract_yaml_from_pdf", lambda *args, **options: f"research_question: q\nconstraints: [{len(plans)}]\n")
        return run(*arguments) if arguments else run("run", "--task-id", "t", "--pdf", "paper.pdf", "--research-question", "q", "--paper-type", "empirical_study",
                                                     "--runtime-config", "runtime.yaml", "--skip-hf-validation")

    monkeypatch.setattr(api, "generate_supplementary_plan", plan)
    assert go()[0] == 0
    (folder / "instruction_gt.txt").write_text("Edited by hand.\n")
    edited = texts(folder)
    plans.append(ValueError("the plan failed"))
    code, _, err = go()
    assert code == 2 and texts(folder / "earlier/1") == edited
    resume = shlex.split(re.search(r"Next: paper2bench (.*)", err)[1])
    plans.append("Plan three")
    assert resume[0] == "resume" and go(*resume)[0] == 0 and "Plan three" in texts(folder)["instruction_gt.txt"]
    assert [path.name for path in (folder / "earlier").iterdir()] == ["1"] and texts(folder / "earlier/1") == edited


def test_only_the_run_that_wrote_a_file_may_replace_it(tmp_path, capsys):
    from paper2bench.generation import DraftFiles
    checkpoint, task = type("Checkpoint", (), {"root": tmp_path / "checkpoint"}), tmp_path / "task"
    task.mkdir()
    first = DraftFiles(task, checkpoint)
    first.write("task_config.yaml", "drafted")
    first.write("task_config.yaml", "repaired")
    DraftFiles(task, checkpoint).write("task_config.yaml", "drafted")  # A resumed run starts again from its saved steps.
    assert not (task / "earlier").exists() and not capsys.readouterr().err
    (task / "task_config.yaml").write_text("edited while the run was stopped")
    DraftFiles(task, checkpoint).write("task_config.yaml", "repaired")
    assert (task / "earlier/1/task_config.yaml").read_text() == "edited while the run was stopped"
    DraftFiles(task).write("task_config.yaml", "another run")
    assert (task / "earlier/2/task_config.yaml").read_text() == "repaired" and capsys.readouterr().err.count("[kept]") == 2


def test_the_kept_draft_stays_out_of_what_is_exported(place, run, draft_again):
    folder, go = draft_again
    go("one", "Plan one")
    go("two", "Plan two")
    assert (folder / "earlier/1").is_dir() and run("export", "--task", folder, "--audience", "candidate", "--output", "out")[0] == 0
    assert sorted(path.name for path in (place / "out").rglob("*")) == ["instruction.txt", "task_config.yaml", "task_manifest.json"]


def unchecked(shown):
    """The lines that say a draft was not checked. They never belong on stdout."""
    assert "not compared" not in shown[1]
    return [line for line in shown[2].splitlines() if "not compared with the paper" in line]


def test_a_draft_made_without_ground_says_that_it_was_not_checked(place, run, drafted, monkeypatch):
    base = ["run", "--task-id", "t", "--pdf", "paper.pdf", "--research-question", "q", "--paper-type", "empirical_study"]
    shown = run(*base)
    [line] = unchecked(shown)
    assert shown[0] == 0 and "output/tasks/t/instruction.txt may give away a result" in line and "--ground" in line and json.loads(shown[1])
    drafted.update({"pass": False, "f1": 62.5})
    assert len(unchecked(run(*base, "--verify"))) == 1
    monkeypatch.setattr(api, "extract_yaml_from_pdf", lambda *args, **options: "- not a mapping")
    shown = run(*base)
    assert shown[0] == 2 and not unchecked(shown)  # There is no draft to speak of.
    checked = type("Result", (), {"task_id": "t", "instruction_path": Path("i"), "instruction_gt_path": Path("g"), "verify_metrics": None,
                                  "extras": {"grounding": {"status": "clean", "files": {"report_markdown": "report.md"}}}})
    monkeypatch.setattr(api, "run", lambda **options: checked)
    assert not unchecked(run(*base, "--ground"))


def test_split_and_resumed_drafts_say_that_they_were_not_checked(place, run, paid, monkeypatch):
    monkeypatch.setattr("paper2bench.tree_parser.extract_rqs_from_tree", lambda tree, **options: [{"index": n, "rq_text": "Q", "subtree": {}} for n in (1, 2)])
    [line] = unchecked(run("run", "--task-id", "t", "--pdf", "paper.pdf", "--split-rqs", "--paper-type", "empirical_study"))
    assert "--research-question" in line and "--ground" in line  # --ground does not go together with --split-rqs.
    run_id = RunJournal("runs").create({"kind": "authoring"})
    drafted = {"pass": True, "scope": "authoring_artifact_generation", "instruction_path": "out/instruction.txt"}
    for report, lines in ((dict(drafted, extras={}), 1), (dict(drafted, extras={"grounding": {"status": "clean"}}), 0), ({"pass": True, "execution": "pass"}, 0)):
        monkeypatch.setattr("paper2bench.workflow.resume", lambda *args, **options: report)
        assert len(unchecked(run("resume", "--run", run_id))) == lines


def test_split_runs_report_missing_and_unscored_tasks(place, run, paid, monkeypatch):
    from paper2bench import tree_parser
    questions = [{"index": number, "rq_text": f"Question {number}", "subtree": {}} for number in (1, 2)]
    reviewed_by = []
    monkeypatch.setattr(tree_parser, "extract_rqs_from_tree", lambda tree, **options: reviewed_by.append(options) or questions)
    drafts = {"t_rq1": {"task_id": "t_rq1", "instruction_gt": "a", "verify": {"pass": False, "eval_mode": "claim_f1", "f1": None}}, "t_rq2": None}
    monkeypatch.setattr(cli, "_run_pipeline_for_rq", lambda pdf, task_id, *args, **options: drafts[task_id])
    base = ["run", "--task-id", "t", "--pdf", "paper.pdf", "--split-rqs"]
    code, out, _ = run(*base)
    assert code == 1 and "not scored (FAIL)" in out and "1 of 2 research questions produced no complete task" in out
    drafts["t_rq1"]["verify"] = None
    assert run(*base)[0] == 1
    for name in drafts:
        drafts[name] = {"task_id": name, "instruction_gt": "a", "verify": None}
    assert run(*base, "--model", "gpt-4o-mini")[0] == 0
    assert [options["polish_model"] for options in reviewed_by] == ["gpt-4o", "gpt-4o", "gpt-4o-mini"]


def test_a_split_run_does_not_keep_the_verdict_of_an_older_draft(place, run, paid, monkeypatch):
    monkeypatch.setattr("paper2bench.tree_parser.extract_rqs_from_tree", lambda tree, **options: [{"index": 0, "rq_text": "Question", "subtree": {}}])
    base = ["run", "--task-id", "t", "--pdf", "paper.pdf", "--split-rqs", "--paper-type", "empirical_study"]
    assert run(*base, "--verify")[0] == 0
    [verdict] = (place / "output").rglob("verify_results.json")
    assert run(*base)[0] == 0 and (verdict.parent / "instruction_gt.txt").exists() and not verdict.exists()


def test_verify_shows_its_verdict(place, run, paid, monkeypatch):
    base = ["verify", "--instruction-gt", "plan.txt", "--pdf", "paper.pdf", "-o", "v.json"]
    code, out, _ = run(*base)
    assert code == 0 and "F1=90.0% (PASS)" in out
    monkeypatch.setattr("paper2bench.verify.verify_instruction_gt", lambda *a, **k: {"pass": False, "eval_mode": "llm_judge", "score": 41})
    code, out, _ = run(*base)
    assert code == 1 and "score=41/100 (FAIL)" in out


def test_calibration_below_its_targets_exits_1(place, run):
    records = [{"id": str(n), "expert": "pass" if n % 2 else "fail", "judge": "pass" if n % 2 else "fail", "expert_evidence": "note"} for n in range(4)]
    atomic_json(place / "records.json", records)
    base = ["calibrate", "--records", "records.json", "--judge-id", "j", "--protocol-sha256", "0" * 64, "-o", "o.json", "--min-labeled"]
    assert run(*base, 4)[0] == 0
    code, out, _ = run(*base, 5)
    assert code == 1 and json.loads(out)["status"] == "insufficient_evidence"


def test_a_run_is_looked_up_without_changing_the_folder(place, run):
    run_id = RunJournal("runs").create({"kind": "execution"})
    assert json.loads(run("status", "--run", run_id)[1])["state"] == "pending"
    code, _, err = run("status", "--run", "unknown")
    assert code == 2 and "--run unknown is not in ./runs" in err
    (place / "bad").mkdir()
    (place / "bad/runs.sqlite3").write_text("not a database " * 100)
    code, _, err = run("status", "--run", run_id, "--runs-dir", "bad")
    assert code == 2 and "bad/runs.sqlite3 cannot be used as a run journal: file is not a database" in err


@pytest.mark.parametrize("command", ["status", "cancel"])
def test_looking_a_run_up_writes_nothing(place, run, command):
    run_id = RunJournal("runs").create({"kind": "execution"})
    code, _, err = run(command, "--run", run_id, "--runs-dir", "rnus")
    assert code == 2 and "rnus holds no recorded runs" in err and not (place / "rnus").exists()
    # A database of another program at that name must stay as it is, not become a journal.
    (place / "other").mkdir()
    with contextlib.closing(sqlite3.connect(place / "other/runs.sqlite3")) as other:
        other.execute("CREATE TABLE notes (text)")
        other.commit()
    before = (place / "other/runs.sqlite3").read_bytes()
    code, _, err = run(command, "--run", run_id, "--runs-dir", "other")
    assert code == 2 and "cannot be used as a run journal" in err
    assert (place / "other/runs.sqlite3").read_bytes() == before and [item.name for item in (place / "other").iterdir()] == ["runs.sqlite3"]


def test_a_failed_command_leaves_another_programs_database_alone(place, run):
    (place / "runs").mkdir()
    with contextlib.closing(sqlite3.connect(place / "runs/runs.sqlite3")) as other:
        other.execute("CREATE TABLE notes (text)")
        other.commit()
    before = (place / "runs/runs.sqlite3").read_bytes()
    assert run("parse", "missing.pdf")[0] == 2
    assert (place / "runs/runs.sqlite3").read_bytes() == before


def test_status_opens_the_journal_for_reading_only(place, run, monkeypatch):
    run_id = RunJournal("runs").create({"kind": "execution"})
    monkeypatch.setattr(RunJournal, "_transaction", lambda self: pytest.fail("status changes the journal"))
    assert json.loads(run("status", "--run", run_id)[1])["id"] == run_id


def test_cancel_still_records_the_request(place, run):
    run_id = RunJournal("runs").create({"kind": "execution"})
    code, out, _ = run("cancel", "--run", run_id)
    assert code == 0 and json.loads(out)["state"] == RunJournal("runs").get(run_id)["state"] == "cancelled"


@pytest.mark.parametrize("spec, state, action", [
    ({"kind": "execution"}, "failed", "resume"), ({"kind": "execution"}, "reconciling", "reconcile"), ({"kind": "execution"}, "succeeded", None),
    ({"kind": "authoring", "generation": {"task_id": "t"}}, "failed", "resume"), ({"kind": "authoring", "generation": None}, "failed", None),
    ({"kind": "authoring", "generation": {"task_id": "t"}}, "reconciling", "reconcile")])
@pytest.mark.parametrize("error, code", [(RuntimeError("worker lost"), 2), (KeyboardInterrupt(), 130)])
def test_a_run_left_behind_is_named_with_a_next_step_that_works(place, run, monkeypatch, spec, state, action, error, code):
    def fail(*args, **options):
        journal = RunJournal(options["runs_dir"])
        run_id = journal.create(spec)
        journal.finish(run_id, journal.begin_attempt(run_id), state, {})
        raise error

    monkeypatch.setattr("paper2bench.workflow.execute", fail)
    RunJournal("kept runs").create({"kind": "execution"})  # An older run is not the one to name.
    shown = run("execute", "--task", KNAPSACK, "--runs-dir", "kept runs")
    advice = re.search(r"Next: paper2bench (.*)", shown[2])
    assert shown[0] == code and not shown[1] and "Traceback" not in shown[2] and bool(advice) == bool(action)
    if action:
        parsed = cli.build_parser().parse_args(shlex.split(advice[1]))
        assert (parsed.command, parsed.runs_dir, parsed.run) == (action, "kept runs", RunJournal("kept runs").summaries()[-1]["id"])


def test_doctor_reports_the_calls_that_a_probe_made(place, run, monkeypatch):
    (place / "runtime.yaml").write_text((ROOT / "examples/runtime.certify-local.yaml").read_text())
    monkeypatch.setattr("paper2bench.certification.certify_runtime", lambda *args, **options: {"status": "failed", "model_calls": 1})
    code, out, _ = run("doctor", "--runtime-config", "runtime.yaml", "--probe", "--role", "author")
    assert code == 1 and json.loads(out)["model_calls"] == 1 and json.loads(out)["model_endpoint_health"] == "failed"
    assert json.loads(out)["next_steps"]["use_models"]["state"] == "failed"
    code, _, err = run("doctor", "--runtime-config", "runtime.yaml", "--role", "author")
    assert code == 2 and "only used together with --probe" in err


ABSENT = """
import builtins
real_import = builtins.__import__
def without(name, *args, **kwargs):
    if name in {"pymupdf", "fitz"}: raise ModuleNotFoundError("absent", name=name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = without
"""
REFUSES_EMPTY = """
import sys, types
class EmptyFileError(RuntimeError): pass
def refuse(**options): raise EmptyFileError("nothing to open")
sys.modules["pymupdf"] = types.SimpleNamespace(open=refuse)
"""
OPENS_EMPTY = """
import contextlib, sys, types
class Empty(list): needs_pass, page_count = False, 0
sys.modules["pymupdf"] = types.SimpleNamespace(open=lambda **options: contextlib.nullcontext(Empty()))
"""
KEY = "Zq7Xw9Vt3Rk5"


@pytest.fixture
def library(monkeypatch):
    """Start the real PDF reader with a stand-in for its library, so that the result does not depend on this machine."""
    from paper2bench import pdf_utils
    worker = pdf_utils._WORKER
    return lambda stand_in: monkeypatch.setattr(pdf_utils, "_WORKER", stand_in + worker)


def next_steps(shown):
    code, out, err = shown
    result = json.loads(out)
    assert code == 0 and not err and result["status"] == "configuration_valid" and result["model_calls"] == 0
    assert all(KEY[start:start + 4] not in out for start in range(len(KEY) - 3))
    assert all(len(sentence) <= 120 for step in result["next_steps"].values() for sentence in step["note"].split(". "))
    return {name: (step["state"], step["note"]) for name, step in result["next_steps"].items()}


def test_doctor_says_what_the_next_steps_still_need(place, run, paid, monkeypatch, library):
    monkeypatch.setattr(socket, "socket", lambda *args, **options: pytest.fail("doctor uses the network"))
    monkeypatch.delenv("OPENAI_API_KEY")
    library(ABSENT)
    steps = next_steps(run("doctor"))
    assert steps["read_papers"][0] == "missing" and "pip install pymupdf" in steps["read_papers"][1]
    default = cli.build_parser().parse_args(["run", "--task-id", "t", "--pdf", "p"]).model
    assert steps["use_models"][0] == "missing" and f"{default}, needs OPENAI_API_KEY, which is not set" in steps["use_models"][1]
    assert "--runtime-config" in steps["use_models"][1]
    assert steps["isolated_runs"][0] == "not_checked" and "--execution" in steps["isolated_runs"][1]
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    state, note = next_steps(run("doctor"))["use_models"]
    assert state == "missing" and "ANTHROPIC_API_KEY is set" in note and "--model" in note
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    for stand_in in (REFUSES_EMPTY, OPENS_EMPTY):
        library(stand_in)
        steps = next_steps(run("doctor", "--execution"))
        assert [steps[name][0] for name in ("read_papers", "use_models", "isolated_runs")] == ["ready", "set_up", "ready"]
        assert "not called" in steps["use_models"][1]
    assert not paid


def test_doctor_names_the_keys_that_a_profile_lacks(place, run, monkeypatch):
    (place / "runtime.yaml").write_text(json.dumps({
        "models": {"team": {"provider": "openai", "model": "x", "credential_ref": "TEAM_VARIABLE"}, "other": {"provider": "anthropic", "model": "claude-x"},
                   "local": {"provider": "ollama", "model": "y"}},
        "roles": {"author": "team", "judge": "team", "reference": "other", "agent": "local"}}))
    monkeypatch.delenv("TEAM_VARIABLE", raising=False)
    state, note = next_steps(run("doctor", "--runtime-config", "runtime.yaml"))["use_models"]
    assert state == "missing" and "TEAM_VARIABLE is not set. These roles need it: author, judge." in note
    assert "ANTHROPIC_API_KEY is not set. These roles need it: reference." in note
    assert "agent" not in note and "OPENAI_API_KEY" not in note  # A local model needs no key, and the profile does not use this one.
    monkeypatch.setenv("TEAM_VARIABLE", KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    state, note = next_steps(run("doctor", "--runtime-config", "runtime.yaml"))["use_models"]
    assert state == "set_up" and "--probe" in note


def test_doctor_checks_the_reader_that_papers_go_through(place, run):
    """No stand-in here. The reader runs apart and does not see every package that this process can import."""
    loads = any(subprocess.run([sys.executable, "-I", "-c", f"import {name}"], capture_output=True).returncode == 0 for name in ("pymupdf", "fitz"))
    assert next_steps(run("doctor"))["read_papers"][0] == ("ready" if loads else "missing")


@pytest.mark.parametrize("missing", ["image", "engine"])
def test_a_missing_worker_image_is_named_with_the_command_that_gets_it(run, place, monkeypatch, missing):
    from paper2bench.executors import docker

    def answer(command, **options):
        words = " ".join(command)
        good = "context inspect" in words or ("docker info" in words and missing == "image")
        text = b"unix:///var/run/docker.sock" if "context" in words else b"linux" if good else b""
        return subprocess.CompletedProcess(command, 0 if good else 1, stdout=text, stderr=b"")

    monkeypatch.setattr(docker.shutil, "which", lambda name: name)
    monkeypatch.setattr(docker, "_command", answer)
    code, out, err = run("doctor", "--execution")
    assert code == 2 and not out and ("start Docker" in err) == (missing == "engine")
    if missing == "image":
        assert "The image python:3.11-slim is not on this machine; run: docker pull python:3.11-slim" in err


def child(tmp_path, code, *, shell=""):
    script = tmp_path / "child.py"
    # A shell ignores Ctrl-C for what it starts in the background, such as a test run, and programs inherit that.
    script.write_text("import signal, sys, time\nsignal.signal(signal.SIGINT, signal.default_int_handler)\n"
                      "from paper2bench import cli, cli_runtime\n" + code)
    environment = {**os.environ, "PYTHONPATH": str(ROOT)}
    command = f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}" + shell
    return subprocess.Popen(["bash", "-c", "exec " + command if not shell else command], cwd=tmp_path, env=environment,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@pytest.mark.skipif(os.name != "posix", reason="uses POSIX signals")
def test_ctrl_c_is_one_line_with_exit_code_130(tmp_path):
    process = child(tmp_path, "def wait(args):\n    print('ready', flush=True)\n    time.sleep(30)\ncli.dispatch = wait\ncli.main(['doctor'])\n")
    assert process.stdout.readline() == "ready\n"
    process.send_signal(signal.SIGINT)
    _, err = process.communicate(timeout=20)
    assert process.returncode == 130 and "stopped before it finished" in err and "Traceback" not in err


@pytest.mark.skipif(os.name != "posix", reason="uses a POSIX shell")
def test_a_reader_that_stops_early_is_not_an_error(tmp_path):
    process = child(tmp_path, "cli.dispatch = lambda args: cli_runtime._print({'k': 'x' * 3000000})\ncli.main(['doctor'])\n", shell=" | head -c 5")
    out, err = process.communicate(timeout=30)
    assert out == "{\n  \"" and err == ""

"""Portable runtime and durable task commands, separate from legacy handlers."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path

from .bundles import export_bundle, validate_task
from .journal import JournalError, RunJournal


def _print(data):
    print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


# -- checks on what a person typed, made before any paid or slow work ---------------------

def number(low, high=None, *, kind=int):
    """An option type that refuses a value outside its range while the options are read."""
    wanted = ("a whole number" if kind is int else "a number") + (f" from {low} to {high}" if high is not None else f", {low} or more")

    def read(text):
        try:
            value = kind(text)
        except ValueError:
            value = None
        if value is None or not low <= value or (high is not None and not value <= high):
            raise argparse.ArgumentTypeError(f"must be {wanted}, not {text!r}")
        return value
    return read


def _exists(option, path):
    if not str(path):
        raise ValueError(f"{option} is empty; give a path")
    if not os.path.exists(path):
        if os.path.islink(path):
            raise ValueError(f"{option} {path} is a link to something that does not exist")
        raise ValueError(f"{option} {path} does not exist" + ("" if Path(path).is_absolute() else f"; relative paths start at {Path.cwd()}"))
    return Path(path)


def input_file(option, path, *, links=True):
    """A file to read. Refuses a missing one, a folder and an empty one, and names the path."""
    path = _exists(option, path)
    if path.is_dir():
        raise ValueError(f"{option} {path} is a folder; give a file")
    if not links and path.is_symlink():
        raise ValueError(f"{option} {path} is a symbolic link; give the file it points to")
    if not os.access(path, os.R_OK):
        raise ValueError(f"{option} {path} cannot be read; check its permissions")
    if path.is_file() and path.stat().st_size == 0:
        raise ValueError(f"{option} {path} is empty")
    return path


def input_pdf(option, path, *, links=True):
    from .pdf_utils import PDFLimits
    path = input_file(option, path, links=links)
    if path.is_file():
        with path.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError(f"{option} {path} is not a PDF; it does not start with %PDF-")
        if path.stat().st_size > PDFLimits.max_file_bytes:
            raise ValueError(f"{option} {path} is larger than the limit of {PDFLimits.max_file_bytes // 1024 ** 2} MiB")
    return path


def input_folder(option, path):
    path = _exists(option, path)
    if not path.is_dir():
        raise ValueError(f"{option} {path} is a file; give a folder")
    return path


def input_text(option, path):
    path = input_file(option, path)
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{option} {path} is not a UTF-8 text file") from error


def named_fields(option, path, text):
    """Read named fields from the text of a YAML or JSON file."""
    import yaml
    kind = "JSON" if Path(path).suffix.lower() == ".json" else "YAML"
    try:
        data = json.loads(text) if kind == "JSON" else yaml.safe_load(text)
    except (ValueError, yaml.YAMLError, RecursionError) as error:
        raise ValueError(f"{option} {path} is not valid {kind}{where(error)}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{option} {path} must hold named fields, not {'a list' if isinstance(data, list) else 'nothing' if data is None else 'a single value'}")
    return data


def where(error, said=""):
    """The line, column and reason of a YAML or JSON mistake, as text to add to a message, unless ``said`` has them."""
    if error is not None and str(error) and str(error) in said:
        return ""
    mark = getattr(error, "problem_mark", None)
    if mark is not None:
        return f" (line {mark.line + 1}, column {mark.column + 1}: {error.problem})"
    if isinstance(error, json.JSONDecodeError):
        return f" (line {error.lineno}, column {error.colno}: {error.msg})"
    return ""


@contextmanager
def naming(option, path):
    """Say which file an error is about, and where in it, when the error does not."""
    try:
        yield
    except UnicodeDecodeError as error:
        raise ValueError(f"{option} {path} is not a UTF-8 text file") from error
    except ValueError as error:
        if str(path) in str(error):
            raise
        raise ValueError(f"{option} {path}: {error}{where(error.__cause__, str(error))}") from error
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(f"{option} {path} has a field in the wrong form: {error}") from error


def input_task(option, path, *, exported=False):
    """A task manifest, or a folder that holds one."""
    path = _exists(option, path)
    if path.is_dir():
        names = ["task_manifest.json"] + (["candidate/task_manifest.json"] if exported else [])
        if not any((path / name).exists() for name in names):
            raise ValueError(f"{option} {path} has no task_manifest.json")
        return path
    return input_file(option, path, links=False)


def _can_create(option, path, parent):
    parent = parent.absolute()
    while not os.path.lexists(parent):
        parent = parent.parent
    if not parent.is_dir():
        raise ValueError(f"{option} {path} cannot be written: {parent} is not a folder")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise ValueError(f"{option} {path} cannot be written: no permission to write in {parent}")


def output_file(option, path, *, keep=(), new=False, in_place=False):
    """A file to write, with its folder made. Checked first, so that finished work is never lost to a bad path.

    Most commands swap the finished file in, which would put a file where a device such as /dev/null was.
    A command that writes into the file itself says in_place=True and may write to /dev/stdout.
    """
    if not str(path):
        raise ValueError(f"{option} is empty; give a file name")
    path = Path(path)
    if path.is_dir():
        raise ValueError(f"{option} {path} is a folder; give a file name in it")
    if not in_place and path.exists() and not path.is_file():
        raise ValueError(f"{option} {path} is not a regular file; choose another name")
    if new and os.path.lexists(path):
        raise ValueError(f"{option} {path} already exists; choose a new name")
    for source in keep:
        if source and path.exists() and os.path.exists(source) and os.path.samefile(path, source):
            raise ValueError(f"{option} {path} would overwrite the input {source}; choose another name")
    if not (in_place and path.exists()):
        _can_create(option, path, path.parent)
    if path.exists() and not os.access(path, os.W_OK):
        raise ValueError(f"{option} {path} cannot be written; check its permissions")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def output_folder(option, path, *, new=False):
    """A folder to write into. With new=True it must not exist yet."""
    if not str(path):
        raise ValueError(f"{option} is empty; give a folder name")
    path = Path(path)
    if new and os.path.lexists(path):
        raise ValueError(f"{option} {path} already exists; choose a new folder")
    if os.path.lexists(path) and not path.is_dir():
        raise ValueError(f"{option} {path} is a file; give a folder")
    _can_create(option, path, path)
    return path


_OTHER_MODELS = re.compile(r"(?:llama|codellama|gemini|gemma|mistral|mixtral|qwen|deepseek|grok|command-r)", re.I)


def _missing_key(model):
    """The environment variable that a hosted model needs and that is not set, if there is one."""
    from .llm import detect_provider
    name = "ANTHROPIC_API_KEY" if detect_provider(model) == "anthropic" else "OPENAI_API_KEY"
    return None if os.environ.get(name) else name


def hosted_models(args):
    """Refuse a model that has nowhere to go before the paper is read or sent. A runtime profile checks its own."""
    from .llm import detect_provider
    from .runtime_config import get_context
    if get_context() is not None:
        return
    advice = "describe the model in a runtime profile and pass it with --runtime-config (see examples/runtime.local.yaml)"
    for option in ("model", "agent_model", "eval_model"):
        name = getattr(args, option, None)
        if name is None:
            continue
        shown, provider = f"--{option.replace('_', '-')} {name}", detect_provider(name)
        if not name.strip():
            raise ValueError(f"--{option.replace('_', '-')} is empty; give a model name")
        if provider != "anthropic" and ("/" in name or _OTHER_MODELS.match(name)):
            raise ValueError(f"{shown} is not an OpenAI or Anthropic model, and nothing else is set up; {advice}")
        key = _missing_key(name)
        if key:
            raise ValueError(f"{shown} needs an API key; set {key}, or to use a local model, {advice}")


def draft_is_clean(extras):
    """Whether a draft made with --ground passed its check, by the rule that check-draft uses. True without --ground."""
    return extras.get("grounding", {}).get("status", "clean") == "clean"


def say_unchecked(command, instruction, how, drafts="the draft was"):
    """Only --ground looks for results of the paper in what the tested agent reads. Say so when it was not used."""
    print(f"paper2bench {command}: {drafts} not compared with the paper, so {instruction} may give away a result. {how}", file=sys.stderr)


def progress_on_stderr():
    """Keep stdout for the JSON result of a command whose steps report their progress."""
    return redirect_stdout(sys.stderr)


def _journal(args):
    """Open the journal that holds this run, for reading only. Opening one at a mistyped path would create it."""
    path = Path(args.runs_dir) / "runs.sqlite3"
    if not path.is_file():
        raise ValueError(f"--runs-dir {args.runs_dir} holds no recorded runs; give the folder that the run was started with")
    journal = RunJournal(args.runs_dir, read_only=True)
    try:
        journal.get(args.run)
    except JournalError as error:
        if str(error) != "Unknown run ID":
            raise ValueError(f"{path} cannot be used as a run journal: {error.__cause__ or error}") from error
        raise ValueError(f"--run {args.run} is not in {args.runs_dir}; check the ID and --runs-dir") from error
    return journal


def _reads_papers():
    """Start the reader that papers go through. It runs apart and does not see every package that this process sees."""
    from .pdf_utils import PDFLimits, _parse_in_worker
    try:
        _parse_in_worker(b"", PDFLimits())
    except Exception as error:  # Whatever is wrong is the answer. It must not stop the other checks.
        if "rejected the input" not in str(error):  # An empty input is refused only once the library has loaded.
            return {"state": "missing", "note": str(error)}
    return {"state": "ready", "note": "The PDF library loads."}


def _uses_models(context):
    """Name the keys that are not set. Never calls a model, and never shows any part of a key."""
    from .runtime_config import RuntimeConfigError
    if context is None:
        missing = _missing_key("gpt-4o")
        if not missing:
            return {"state": "set_up", "note": "OPENAI_API_KEY is set for the default model, gpt-4o. The model was not called."}
        other = ("For a local model, pass --runtime-config (see examples/runtime.local.yaml)." if _missing_key("claude-")
                 else "ANTHROPIC_API_KEY is set, so you can name a claude model with --model.")
        return {"state": "missing", "note": f"The default model, gpt-4o, needs {missing}, which is not set. {other}"}
    missing = {}
    for role in sorted(context.config.roles):
        ref = context.resolve(role)
        try:
            context.credential(ref)
        except RuntimeConfigError:
            missing.setdefault(ref.credential_ref or f"{ref.provider.upper()}_API_KEY", []).append(role)
    if missing:
        return {"state": "missing", "note": " ".join(f"{name} is not set. These roles need it: {', '.join(roles)}." for name, roles in missing.items())}
    return {"state": "set_up", "note": "Every role in the profile has a model and any key it needs. Add --probe to call one."}


def doctor(args):
    from . import __version__
    from .runtime_config import get_context
    from .providers import get_adapter
    context = get_context()
    if not args.probe and (args.role or args.probe_output is not None or args.allow_cloud):
        raise ValueError("--role, --probe-output and --allow-cloud are only used together with --probe")
    result = {"version": __version__, "status": "configuration_valid", "model_calls": 0,
              "model_endpoint_health": "not_probed", "offline_enforcement": "not_attested",
              "next_steps": {"read_papers": _reads_papers(), "use_models": _uses_models(context),
                             "isolated_runs": {"state": "not_checked", "note": "Not checked. Add --execution to check Docker or the worker."}}}
    if context:
        for role in context.config.roles:
            context.resolve(role)
        result["runtime"] = context.config.to_dict()
        result["adapter_capabilities"] = {n: get_adapter(m.provider).capabilities()
                                          for n, m in context.config.models.items()}
    if args.execution:
        from .executor_factory import build_executor
        result["execution"] = build_executor(image=args.execution_image).preflight()
        result["next_steps"]["isolated_runs"] = {"state": "ready", "note": "The worker answered."}
    if args.probe:
        if context is None:
            raise ValueError("Live probes require an explicit bounded runtime profile; pass one with --runtime-config")
        if args.probe_output is not None:
            output_file("--probe-output", args.probe_output, new=True)
        from .certification import certify_runtime
        result["certification"] = certify_runtime(context.config, roles=args.role,
            output_path=args.probe_output, probe_max_tokens=args.max_probe_tokens, allow_cloud=args.allow_cloud)
        result.update(model_calls=result["certification"]["model_calls"], model_endpoint_health=result["certification"]["status"])
        passed = result["certification"]["status"] == "passed"
        result["next_steps"]["use_models"] = {"state": "ready" if passed else "failed", "note": "See certification for what the probe found."}
    _print(result)
    if args.probe:
        return 0 if result["certification"]["status"] == "passed" else 1


def validate(args):
    input_task("--task", args.task)
    with naming("--task", args.task):
        manifest = validate_task(args.task, require_executable=args.executable)
    _print({"schema_valid": True, "task_id": manifest["task_id"],
            "readiness": manifest["readiness"], "pinned_files": len(manifest["files"]),
            "scientific_validity": "requires_curator_assessment"})


def export(args):
    input_task("--task", args.task, exported=True)
    output_folder("--output", args.output, new=True)
    with naming("--task", args.task):
        result = export_bundle(args.task, args.output, audience=args.audience)
    _print({"manifest": str(result), "audience": args.audience})


def execute(args):
    from .workflow import execute as run
    from .bundles import read_json
    input_task("--task", args.task)
    with naming("--task", args.task):
        validate_task(args.task, require_executable=True)
    if args.evaluation_bundle is not None:
        input_file("--evaluation-bundle", args.evaluation_bundle, links=False)
        with naming("--evaluation-bundle", args.evaluation_bundle):
            read_json(args.evaluation_bundle)
    output_folder("--runs-dir", args.runs_dir)
    report = run(args.task, evaluation_bundle=args.evaluation_bundle,
                 runs_dir=args.runs_dir, image=args.execution_image, evaluation_profile=args.evaluation_profile,
                 seed=args.seed)
    _print(report)
    return 0 if report["pass"] else 1


def status(args):
    _print(_journal(args).get(args.run))


def cancel(args):
    _journal(args)
    state = RunJournal(args.runs_dir).request_cancel(args.run)
    _print({"run_id": args.run, "state": state,
            "note": "Active controller confirms termination; a stopped controller requires reconciliation"})


def resume(args):
    from .workflow import resume as run
    _journal(args)
    with progress_on_stderr():
        report = run(args.run, runs_dir=args.runs_dir)
    _print(report)
    if report.get("scope") == "authoring_artifact_generation" and "grounding" not in report["extras"]:
        say_unchecked("resume", report["instruction_path"], "To check it, draft it again with run --ground.")
    return 0 if report["pass"] and draft_is_clean(report.get("extras", {})) else 1


def reproduce(args):
    from .workflow import reproduce as run
    _journal(args)
    report = run(args.run, runs_dir=args.runs_dir)
    _print(report)
    return 0 if report["pass"] else 1


def reconcile(args):
    from .workflow import reconcile as run
    _journal(args)
    _print(run(args.run, runs_dir=args.runs_dir, terminate=args.terminate, count_as_used=args.count_as_used))


def index_paper(args):
    from .evidence import index_paper as index
    from .bundles import atomic_json
    input_pdf("--pdf", args.pdf, links=False)
    output_file("--output", args.output, keep=[args.pdf])
    with naming("--pdf", args.pdf):
        data = index(args.pdf, max_span_chars=args.span_chars)
    atomic_json(args.output, data)
    _print({"index": args.output, "source_sha256": data["source"]["sha256"],
            "spans": len(data["spans"]), "scientific_readiness": "not_assessed"})


def select_context(args):
    from .evidence import load_index
    from .paper_context import select_context as select
    from .bundles import atomic_json
    input_file("--index", args.index, links=False)
    output_file("--output", args.output, keep=[args.index])
    with naming("--index", args.index):
        index = load_index(args.index)
    result = select(index, args.query, budget_bytes=args.budget_bytes)
    atomic_json(args.output, result)
    _print({"selection": args.output, "coverage": result["coverage"], "readiness": result["readiness"]})


def extract_evidence(args):
    from .evidence import load_index
    from .paper_context import extract_requirements
    from .bundles import atomic_json
    input_file("--index", args.index, links=False)
    checkpoint = output_file("--checkpoint", args.checkpoint, keep=[args.index])
    output_file("--output", args.output, keep=[args.index, args.checkpoint])
    if args.retry_failed or not checkpoint.exists():  # A finished checkpoint needs no model.
        hosted_models(args)
    with naming("--index", args.index):
        index = load_index(args.index)
    result = extract_requirements(index, model=args.model, checkpoint_path=args.checkpoint,
        chunk_bytes=args.chunk_bytes, max_chunks=args.max_chunks, max_tokens=args.max_tokens,
        retry_failed=args.retry_failed)
    atomic_json(args.output, result)
    failed = [chunk["reason"] for chunk in result["chunks"] if chunk["status"] == "error"]
    _print({"requirements": args.output, "status": result["status"], "found": len(result["requirements"]),
            "chunks": {"total": result["total_chunks"], "failed": len(failed), "skipped": len(result["omitted_chunk_ids"])},
            "failure_reasons": sorted(set(failed)), "scientific_readiness": "needs_review"})
    return 0 if result["status"] == "complete" else 1


def check_draft(args):
    """Audit an existing draft, including one edited by hand. Never calls a model."""
    from .bundles import _read_regular_file, atomic_bytes, atomic_json, read_json
    from .evidence import index_paper as index_pdf, load_index
    from .grounded_authoring import reviewed_requirements
    from .grounding import audit_draft, checked_requirements, report_markdown
    task = input_folder("--task", args.task)
    saved = task / "grounding"
    if args.pdf and args.index:
        raise ValueError("Choose --pdf or --index, not both")
    for name in ("task_config.yaml", "instruction.txt", "instruction_gt.txt"):
        if not (task / name).exists():
            raise ValueError(f"--task {task} has no {name}; give the folder of one task, such as ./output/tasks/my_task")
    if not (args.pdf or args.index) and not (saved / "evidence_index.json").exists():
        raise ValueError(f"--task {task} was not made with run --ground, so give its paper with --pdf")
    if not args.requirements and not (saved / "requirements.json").exists():
        raise ValueError(f"--task {task} was not made with run --ground, so give a requirements file with --requirements (see evidence-extract)")
    if args.pdf:
        input_pdf("--pdf", args.pdf, links=False)
    for option, path in (("--index", args.index), ("--requirements", args.requirements)):
        if path:
            input_file(option, path, links=False)
    inputs = [task / "task_config.yaml", task / "instruction.txt", task / "instruction_gt.txt", args.pdf,
              args.index or saved / "evidence_index.json", args.requirements or saved / "requirements.json"]
    output_file("--output", args.output, keep=inputs)
    if args.markdown:
        output_file("--markdown", args.markdown, keep=[*inputs, args.output])
    if args.html is not None:
        output_file("--html", args.html, keep=[*inputs, args.output, *([args.markdown] if args.markdown else [])])
        for option, path in (("--output", args.output), ("--markdown", args.markdown)):
            if path and Path(path).resolve() == Path(args.html).resolve():      # Neither has to exist yet.
                raise ValueError(f"--html {args.html} is also the file for {option}; choose another name")
    paper = args.pdf or args.index or saved / "evidence_index.json"
    with naming("--pdf" if args.pdf else "--index", paper):
        index = index_pdf(paper) if args.pdf else load_index(paper)
    manifest = task / "task_manifest.json"
    if not (args.pdf or args.index) and manifest.exists():
        # A later draft without --ground replaces the draft but not the evidence of the earlier one.
        with naming("the draft's", manifest):
            named = read_json(manifest)
        named = named.get("source") if isinstance(named, dict) else None
        named = named.get("paper_sha256") if isinstance(named, dict) else None
        if named is not None and named != index["source"]["sha256"]:
            raise ValueError("The saved evidence is from another paper; give --pdf" + ("" if args.requirements else " and --requirements (see evidence-extract)"))
    source = args.requirements or saved / "requirements.json"
    with naming("--requirements", source):
        extraction = reviewed_requirements(source)
        checked_requirements(extraction["requirements"], index)
        recorded = read_json(source, limit=32 * 1024 * 1024)
        if isinstance(recorded, dict) and recorded.get("status") not in (None, "complete"):
            extraction["status"] = recorded["status"]         # A partial extraction stays partial.
    config_path = task / "task_config.yaml"
    config = named_fields("the draft's", config_path, _read_regular_file(config_path, 8 * 1024 * 1024).decode("utf-8"))
    instruction = _read_regular_file(task / "instruction.txt", 8 * 1024 * 1024).decode("utf-8")
    combined = _read_regular_file(task / "instruction_gt.txt", 8 * 1024 * 1024).decode("utf-8")
    plan = combined[len(instruction.rstrip()):] if combined.startswith(instruction.rstrip()) else combined
    plan = plan.lstrip("\n").removeprefix("---").lstrip("\n")
    report = audit_draft(index, extraction["requirements"], config=config, plan=plan, instruction=instruction,
                         research_question=str(config.get("research_question", "")), extraction=extraction)
    atomic_json(args.output, report)
    if args.markdown:
        atomic_bytes(args.markdown, report_markdown(report).encode("utf-8"))
    if args.html:
        from .review_page import review_html
        config_text = _read_regular_file(task / "task_config.yaml", 8 * 1024 * 1024).decode("utf-8")
        atomic_bytes(args.html, review_html(index, extraction["requirements"], config_text, plan, instruction, report).encode("utf-8"))
    _print({"report": str(args.output), **({"page": str(args.html)} if args.html else {}), "status": report["status"], "inconclusive_because": report["inconclusive_because"],
            **report["summary"], "findings": [
                {"id": item["id"], "severity": item["severity"], "where": f"{item['artifact']} {item['location']}", "message": item["message"]}
                for item in report["findings"] if item["severity"] != "info"][:50], "scientific_verdict": "not_assessed"})
    return 0 if report["status"] == "clean" else 1


def build_task(args):
    """Freeze a scored task from a reviewed description. Never runs the submission or calls a model."""
    from .bundles import MAX_JSON_BYTES
    from .task_builder import build_task as build
    if input_file("the description", args.description, links=False).stat().st_size <= MAX_JSON_BYTES:
        named_fields("the description", args.description, input_text("the description", args.description))
    if args.paper is not None:
        input_file("--paper", args.paper, links=False)
    output_folder("--output", args.output, new=True)
    index = None
    if args.paper is not None:
        with naming("--paper", args.paper):
            index = _paper_index(args.paper)
    with naming("the description", args.description):
        result = build(args.description, args.output, index=index)
    _print(result)


def _paper_index(path):
    """Index a paper given as a PDF, as page-marked text or as a saved index."""
    from .bundles import _read_regular_file
    from .evidence import index_paper as index_pdf, index_text, load_index
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return load_index(path)
    return index_text(_read_regular_file(path, 8 * 1024 * 1024).decode("utf-8")) if suffix == ".txt" else index_pdf(path)


def validate_protocol(args):
    from .bundles import read_json, validate_task
    from .evaluation.science import freeze_protocol
    input_task("--task", args.task)
    input_file("--protocol", args.protocol, links=False)
    with naming("--task", args.task):
        manifest = validate_task(args.task, require_executable=True)
    with naming("--protocol", args.protocol):
        data = read_json(args.protocol)
        if not isinstance(data, dict):
            raise ValueError("a protocol must hold named fields, not a list or a single value")
        frozen = freeze_protocol(data.get("protocol", data), task_manifest=manifest,
                                 submission_sha256=manifest["files"][manifest["entrypoint"]])
    _print({"schema_valid": True, "protocol_sha256": frozen.sha256,
            "profile": frozen.as_dict()["profile"], "scope": "contract_validation_not_independent_scientific_review"})


def calibrate(args):
    from .bundles import read_json, atomic_json
    from .evaluation.calibration import calibration_report
    input_file("--records", args.records, links=False)
    output_file("--output", args.output, keep=[args.records])
    if not re.fullmatch(r"[0-9a-f]{64}", args.protocol_sha256):
        raise ValueError("--protocol-sha256 must be the 64 hexadecimal digits that validate-protocol prints")
    with naming("--records", args.records):
        data = read_json(args.records)
        records = data.get("records") if isinstance(data, dict) else data
        report = calibration_report(records, judge_id=args.judge_id, protocol_sha256=args.protocol_sha256,
                                    min_labeled=args.min_labeled)
    atomic_json(args.output, report)
    _print(report)
    return 0 if report["status"] == "sample_targets_met" else 1


def register(subparsers):
    doctor_p = subparsers.add_parser("doctor", help="Validate runtime settings without paid inference")
    doctor_p.add_argument("--execution", action="store_true", help="Also preflight isolated execution")
    doctor_p.add_argument("--probe", action="store_true", help="Explicitly invoke bounded public-fixture model probes")
    doctor_p.add_argument("--allow-cloud", action="store_true", help="Permit explicitly credential-bound nonlocal probes")
    doctor_p.add_argument("--role", action="append", default=None)
    doctor_p.add_argument("--max-probe-tokens", type=number(1, 128), default=32)
    doctor_p.add_argument("--probe-output", default=None)
    doctor_p.set_defaults(func=doctor)
    v = subparsers.add_parser("validate", help="Check bounded task schema and pinned files")
    v.add_argument("--task", required=True)
    v.add_argument("--executable", action="store_true")
    v.set_defaults(func=validate)
    ex = subparsers.add_parser("export", help="Export an explicit candidate or curator bundle")
    ex.add_argument("--task", required=True)
    ex.add_argument("--audience", required=True, choices=["candidate", "curator"])
    ex.add_argument("--output", required=True)
    ex.set_defaults(func=export)
    run = subparsers.add_parser("execute", help="Execute a pinned submission in isolation")
    run.add_argument("--task", required=True)
    run.add_argument("--evaluation-bundle")
    run.add_argument("--evaluation-profile", default="execution/v1", choices=["execution/v1", "method_output/v1", "reproduction/v1", "transfer/v1"])
    run.add_argument("--seed", type=number(0, 2 ** 32 - 1), default=None)
    run.set_defaults(func=execute)
    for name, function, purpose in (("status", status, "Show the state, attempts and budget of a recorded run"),
                                    ("cancel", cancel, "Ask a recorded run to stop"),
                                    ("resume", resume, "Continue a recorded run that failed or was blocked"),
                                    ("reproduce", reproduce, "Start a recorded run again as a new, linked run")):
        p = subparsers.add_parser(name, help=purpose)
        p.add_argument("--run", required=True, help="ID of the run, as printed by the command that started it")
        p.set_defaults(func=function)
    reconciliation = subparsers.add_parser("reconcile", help="Look at a run whose job or model request has no known outcome, and settle it if asked")
    reconciliation.add_argument("--run", required=True)
    decision = reconciliation.add_mutually_exclusive_group()
    decision.add_argument("--terminate", action="store_true", help="End the recorded job of an execution or protocol run")
    decision.add_argument("--count-as-used", action="store_true",
                          help="Authoring runs: count model requests without a known outcome as used in full, so that resume can go on")
    reconciliation.set_defaults(func=reconcile)
    evidence = subparsers.add_parser("index", help="Index PDF pages, sections and source spans")
    evidence.add_argument("--pdf", required=True)
    evidence.add_argument("--span-chars", type=number(64, 32000), default=6000)
    evidence.add_argument("-o", "--output", required=True)
    evidence.set_defaults(func=index_paper)
    selection = subparsers.add_parser("select-context", help="Select bounded source context with explicit coverage")
    selection.add_argument("--index", required=True)
    selection.add_argument("--query", default="")
    selection.add_argument("--budget-bytes", type=number(256, 1024 ** 2), default=24000)
    selection.add_argument("-o", "--output", required=True)
    selection.set_defaults(func=select_context)
    extraction = subparsers.add_parser("evidence-extract", help="Extract quote-grounded requirements in checkpointed chunks")
    extraction.add_argument("--index", required=True)
    extraction.add_argument("--model", default="gpt-4o")
    extraction.add_argument("--checkpoint", required=True)
    extraction.add_argument("--chunk-bytes", type=number(512, 1024 ** 2), default=12000)
    extraction.add_argument("--max-chunks", type=number(1, 256), default=64)
    extraction.add_argument("--max-tokens", type=number(1, 32768), default=2048)
    extraction.add_argument("--retry-failed", action="store_true")
    extraction.add_argument("-o", "--output", required=True)
    extraction.set_defaults(func=extract_evidence)
    draft = subparsers.add_parser("check-draft", help="Check a draft task against its paper without calling a model")
    draft.add_argument("--task", required=True, help="Task directory with task_config.yaml, instruction.txt and instruction_gt.txt")
    draft.add_argument("--pdf", default=None, help="Paper PDF (default: the index saved by run --ground)")
    draft.add_argument("--index", default=None, help="Evidence index from the index command")
    draft.add_argument("--requirements", default=None, help="Requirements JSON (default: the file saved by run --ground)")
    draft.add_argument("--markdown", default=None, help="Also write a short report for a reviewer")
    draft.add_argument("--html", default=None, help="Also write a page that shows the draft next to the paper")
    draft.add_argument("-o", "--output", required=True)
    draft.set_defaults(func=check_draft)
    builder = subparsers.add_parser("build-task", help="Freeze a scored task from one reviewed file, without scoring code")
    builder.add_argument("description", help="YAML with the task, files, scoring rules and example answers")
    builder.add_argument("--paper", default=None, help="Paper that evidence quotes come from (.pdf, .txt or a saved .json index)")
    builder.add_argument("-o", "--output", required=True)
    builder.set_defaults(func=build_task)
    protocol = subparsers.add_parser("validate-protocol", help="Validate a source-bound frozen scientific contract")
    protocol.add_argument("--task", required=True)
    protocol.add_argument("--protocol", required=True)
    protocol.set_defaults(func=validate_protocol)
    calibration = subparsers.add_parser("calibrate", help="Compare recorded judge verdicts with expert labels")
    calibration.add_argument("--records", required=True)
    calibration.add_argument("--judge-id", required=True)
    calibration.add_argument("--protocol-sha256", required=True)
    calibration.add_argument("--min-labeled", type=number(1), default=30)
    calibration.add_argument("-o", "--output", required=True)
    calibration.set_defaults(func=calibrate)
    from .runs_page import add_runs_parser
    add_runs_parser(subparsers)
    for name, p in subparsers.choices.items():
        p.add_argument("--runtime-config", default=None, help="Explicit role/provider/policy configuration")
        p.add_argument("--model-runs-dir", default="./runs", help="Durable model budget journal directory")
        p.add_argument("--offline", action="store_true", help="Require local-only policy; no cloud fallback")
        if name in {"doctor", "execute", "verify", "run"}:
            p.add_argument("--execution-image", default=None, help="Staged trusted execution image (never pulled automatically)")
        if name in {"execute", "status", "cancel", "resume", "reproduce", "reconcile"}:
            p.add_argument("--runs-dir", default="./runs", help="Folder that holds the recorded runs (default: ./runs)")
        if name in {"verify", "run"}:
            p.add_argument("--code-timeout", type=number(1), default=300, help="Seconds that one code block may run")
    subparsers.choices["verify"].add_argument("--data-file", action="append", default=None,
                                              help="Explicit relative input allowlist (repeatable)")


def dispatch(args):
    from .runtime_config import RuntimeConfigError, get_context, load_runtime_config, runtime_scope
    source = args.runtime_config or os.environ.get("PAPER2BENCH_RUNTIME_CONFIG")
    scope = nullcontext(get_context())
    if source:
        option = "--runtime-config" if args.runtime_config else "PAPER2BENCH_RUNTIME_CONFIG"
        input_file(option, source)
        with naming(option, source):
            config = load_runtime_config(source)
        if args.offline and config.policy["data_egress"] != "local_only":
            raise RuntimeConfigError("--offline requires a local_only runtime profile")
        # Offline describes a restrictive routing policy. Verified egress attestation is
        # unavailable to this CLI and fails closed if required by the supplied profile.
        if args.command in {"parse", "classify", "extract", "plan", "specextract", "generate", "verify", "evidence-extract"} or (args.command == "run" and args.split_rqs) or (args.command == "doctor" and args.probe):
            from .model_runs import durable_runtime_scope
            scope = durable_runtime_scope(config, runs_dir=args.model_runs_dir)
        else:
            scope = runtime_scope(config)
    elif args.offline:
        raise RuntimeConfigError("--offline requires a local runtime profile; pass one with --runtime-config (see examples/runtime.local.yaml)")
    with scope:
        if source:
            context = get_context()
            for role in context.config.roles:
                context.resolve(role)
        if getattr(args, "verify", False):
            from .cli import _executor
            from .execution_policy import admit_limits
            admit_limits({"timeout_seconds": args.code_timeout})  # Verification comes last, after the paid steps.
            _executor(args).preflight()
        return args.func(args)

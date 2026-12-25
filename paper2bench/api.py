"""Public Python SDK entrypoint for Paper2Bench.

Example::

    import paper2bench
    result = paper2bench.run(
        pdf="paper.pdf",
        research_question="Does X improve Y?",
        api_key="sk-...",          # OpenAI or Anthropic key (router decides by model name)
        output_dir="./out",
    )
    print(result.instruction_path)
    print(result.paper_type)        # auto-classified unless paper_type= was passed

The SDK orchestrates the same five core stages as ``paper2bench run``:
parse tree -> (auto-)classify -> extract YAML -> render instruction.txt ->
build instruction_gt.txt. Optionally verifies (claim-F1 or LLM-judge).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union
from contextlib import nullcontext

import yaml

from . import instruction_generator
from .instruction_generator import extract_yaml_from_pdf, render_instruction
from .paper_classifier import PAPER_TYPES, classify_paper
from .plan_generator import build_instruction_gt, generate_supplementary_plan
from .tree_parser import parse_paper_to_tree


@dataclass
class BenchmarkResult:
    """Output bundle from a successful pipeline run."""

    task_id: str
    paper_type: str
    pdf_path: Path
    tree_path: Path
    config_path: Path
    instruction_path: Path
    instruction_gt_path: Path
    config: dict
    instruction: str
    instruction_gt: str
    classification: Optional[dict] = None
    verify_metrics: Optional[dict] = None
    extras: dict = field(default_factory=dict)


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    if s and len(s) <= 80:
        return s
    # Too long for a task ID, or nothing left of a name in another script. The
    # hash keeps such names apart, so one paper does not replace another's files.
    return (s[:71].rstrip("_") or "task") + "_" + hashlib.sha256(name.encode("utf-8", "surrogateescape")).hexdigest()[:8]


def _dates_as_text(value):
    """YAML reads a bare 2024-05-01 as a date, which the JSON records of a run cannot hold.

    A bare 5 as the name of a field is a number, which they cannot sort among other names.
    """
    if isinstance(value, dict):
        return {str(key): _dates_as_text(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_dates_as_text(item) for item in value]
    return value.isoformat() if isinstance(value, datetime.date) else value


def _run(
    *,
    pdf: Union[str, Path],
    research_question: str,
    paper_type: Optional[str] = None,
    api_key: Optional[str] = None,
    output_dir: Union[str, Path] = "./output",
    task_id: Optional[str] = None,
    model: str = "gpt-4o",
    template: Union[str, Path, None] = None,
    validate_hf_loaders: bool = True,
    verify: bool = False,
    eval_mode: str = "claim_f1",
    agent_model: Optional[str] = None,
    eval_model: Optional[str] = None,
    executor=None,
    execution_options=None,
    checkpoint=None,
    verification_data_dir=None,
    grounding=None,
) -> BenchmarkResult:
    """Run the full Paper2Bench pipeline on a local PDF.

    BYOK: pass ``api_key`` (OpenAI or Anthropic, depending on ``model``) or
    let the underlying ``paper2bench.llm.chat`` read ``OPENAI_API_KEY`` /
    ``ANTHROPIC_API_KEY`` from the environment.

    Parameters
    ----------
    pdf : str | Path
        Local path to the paper PDF. The SDK does not download papers; for
        arXiv search use the CLI's ``download`` subcommand or call
        ``paper2bench.downloader.find_and_download`` directly.
    research_question : str
        The question the agent will be asked to investigate.
    paper_type : Optional[str]
        Override the classifier; one of ``llm_evaluation`` /
        ``novel_architecture`` / ``empirical_study``. If ``None``, the
        classifier picks one and its result is stored in
        ``BenchmarkResult.classification``.
    api_key : Optional[str]
        Provider key. Routed by ``model`` name (see ``paper2bench.llm``).
    output_dir : str | Path
        Base directory for ``trees/`` and ``tasks/<task_id>/``.
    task_id : Optional[str]
        Stem of generated filenames. If ``None``, derived from the PDF name.
    model : str
        LLM model ID. Defaults to ``"gpt-4o"`` to match the CLI; override
        with ``"gpt-4o-mini"`` for tier-1-friendly runs.
    template : Optional[str | Path]
        Custom Jinja-style template path for ``render_instruction``.
    validate_hf_loaders : bool
        When ``True``, ``extract_yaml_from_pdf`` validates HuggingFace
        loader IDs against the Hub and demotes hallucinated paths.
    verify : bool
        After producing ``instruction_gt.txt``, run an agent against it and
        score with claim-F1 (or LLM-judge if ``eval_mode="llm_judge"``).
        Adds ``verify_metrics`` to the result.
    eval_mode : str
        ``"claim_f1"`` (default) or ``"llm_judge"`` -- only used when
        ``verify=True``.
    """
    pdf_path = Path(pdf).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    out = Path(output_dir)
    if task_id is None:
        task_id = _slugify(pdf_path.stem)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", task_id):
        raise ValueError("task_id must be a normalized identifier, not a path")

    trees_dir = out / "trees"
    tasks_dir = out / "tasks" / task_id
    trees_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)
    stage = checkpoint.run_stage if checkpoint is not None else lambda name, operation: operation()

    # Optional: read quote-grounded requirements before any drafting starts.
    index = extraction = None
    if grounding is not None:
        from . import grounded_authoring
        from .evidence import index_paper
        index = index_paper(pdf_path)
        extraction = (grounded_authoring.reviewed_requirements(grounding.requirements) if grounding.requirements
                      else stage("requirements", lambda: grounded_authoring.extract(index, grounding, model=model, api_key=api_key,
                                                                                     drafting_calls=4 if paper_type is None else 3)))
        from .grounding import checked_requirements
        extraction = dict(extraction, requirements=checked_requirements(extraction["requirements"], index))

    # Stage 1: parse the problem tree.
    tree = stage("parse", lambda: parse_paper_to_tree(str(pdf_path), model=model, api_key=api_key))
    tree_path = trees_dir / f"{task_id}_tree.json"
    tree_path.write_text(
        json.dumps(tree, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Stage 1b: classify (or use override).
    classification: Optional[dict] = None
    if paper_type is None:
        classification = stage("classify", lambda: classify_paper(str(pdf_path), model=model, api_key=api_key))
        paper_type = classification.get("type", "llm_evaluation")

    # Stage 2: extract task config YAML (validator runs inside on HF loaders).
    from .bundles import canonical_json, public_config
    from .generation import DraftFiles
    config_path = tasks_dir / "task_config.yaml"
    draft_files = DraftFiles(tasks_dir, checkpoint)

    def validated_extraction():
        try:
            value = extract_yaml_from_pdf(str(pdf_path), research_question=research_question,
                task_id=task_id, model=model, api_key=api_key, tree_json_path=str(tree_path),
                paper_type=paper_type, validate_hf_loaders=validate_hf_loaders)
        except yaml.YAMLError as error:  # A local-only run reads the text inside this call.
            raise ValueError(f"The model's task_config.yaml is not valid YAML ({error})") from error
        try:
            data = yaml.safe_load(value)
            if not isinstance(data, dict):
                raise ValueError("it is not a mapping")
            # The model copies these three from the prompt. The run decides them, so a copy
            # that is missing or changed must not send the agent after another question.
            kept = {**_dates_as_text(data), "task_id": task_id, "paper_type": paper_type,
                    "research_question": research_question}
            # The instruction, the manifest and the run record are made from this later. What
            # they cannot take must fail here, where a resume asks the model again.
            instruction_generator.render_instruction(kept)
            public_config(kept)
            canonical_json(kept)
        except (yaml.YAMLError, ValueError, TypeError, AttributeError, KeyError) as error:
            saved = draft_files.write_unusable(value)
            raise ValueError(f"The model's task_config.yaml cannot be used ({type(error).__name__}: {error}). "
                             f"Its text is saved in {saved}") from error
        return value if kept == data else yaml.safe_dump(kept, sort_keys=False, allow_unicode=True)

    yaml_content = stage("extract", validated_extraction)
    draft_files.write("task_config.yaml", yaml_content)
    config = yaml.safe_load(yaml_content)

    # Stage 3: render instruction.txt.
    instruction = stage("render", lambda: render_instruction(
        config, template_path=str(template) if template else None
    ))
    instruction_path = tasks_dir / "instruction.txt"
    draft_files.write("instruction.txt", instruction)

    # Stage 4: supplementary plan and combine into instruction_gt.
    supplement = stage("plan", lambda: generate_supplementary_plan(
        str(pdf_path),
        base_instruction=instruction,
        model=model,
        api_key=api_key,
        tree_json_path=str(tree_path),
        **({"source_requirements": grounded_authoring.requirements_for_prompt(extraction["requirements"])} if grounding is not None else {}),
    ))
    extras: dict[str, Any] = {}
    if grounding is not None:
        def render(value):
            return render_instruction(value, template_path=str(template) if template else None)

        grounded = grounded_authoring.ground_draft(
            index, extraction, grounded_authoring.Draft(yaml_content, supplement), research_question=research_question,
            render=render, options=grounding, model=model, api_key=api_key, stage=stage)
        if grounded["draft"].config_text != yaml_content:
            yaml_content = grounded["draft"].config_text
            config = _dates_as_text(yaml.safe_load(yaml_content))
            draft_files.write("task_config.yaml", yaml_content)
            instruction = render(config)
            draft_files.write("instruction.txt", instruction)
        supplement = grounded_authoring.strip_tags(grounded["draft"].plan)

        def same_list(path):
            # A run also saves other fields with the list, so the file differs even when a corrected list was used as it is.
            try:
                return checked_requirements(grounded_authoring.reviewed_requirements(path)["requirements"], index) == extraction["requirements"]
            except Exception:  # Not readable, or about another paper. Then it is certainly not the same.
                return False

        draft_files.before_replacing("grounding/requirements.json", same_list)
        files = grounded_authoring.write_artifacts(tasks_dir / "grounding", index, extraction, grounded)
        extras["grounding"] = grounded_authoring.summary(grounded, files)
    instruction_gt = build_instruction_gt(instruction, supplement)
    instruction_gt_path = tasks_dir / "instruction_gt.txt"
    # A verdict left by an earlier run of this task is about the draft replaced here.
    # Its own copy stays with that agent run as evaluation_report.json.
    (tasks_dir / "verify_results.json").unlink(missing_ok=True)
    draft_files.write("instruction_gt.txt", instruction_gt)

    # Stage 5 (optional): verify by running an agent against instruction_gt.
    verify_metrics: Optional[dict[str, Any]] = None
    if verify:
        from .verify import verify_instruction_gt
        verify_metrics = stage("verify", lambda: verify_instruction_gt(
            str(instruction_gt_path),
            str(pdf_path),
            data_dir=str(verification_data_dir) if verification_data_dir is not None else None,
            agent_model=agent_model or model,
            eval_model=eval_model or model,
            api_key=api_key,
            executor=executor,
            execution_options=execution_options,
            research_question=research_question,
            eval_mode=eval_mode,
        ))
        (tasks_dir / "verify_results.json").write_text(
            json.dumps(verify_metrics, indent=2), encoding="utf-8",
        )

    return BenchmarkResult(
        task_id=task_id,
        paper_type=paper_type,
        pdf_path=pdf_path,
        tree_path=tree_path,
        config_path=config_path,
        instruction_path=instruction_path,
        instruction_gt_path=instruction_gt_path,
        config=config,
        instruction=instruction,
        instruction_gt=instruction_gt,
        classification=classification,
        verify_metrics=verify_metrics,
        extras=extras,
    )


def run(
    *, pdf: Union[str, Path], research_question: str, paper_type: Optional[str] = None,
    api_key: Optional[str] = None, output_dir: Union[str, Path] = "./output",
    task_id: Optional[str] = None, model: str = "gpt-4o", template=None,
    validate_hf_loaders: bool = True, verify: bool = False, eval_mode: str = "claim_f1",
    runtime_config=None, agent_model=None, eval_model=None, executor=None, execution_options=None,
    model_runs_dir="./runs",
    generation_run_id=None,
    grounding=None,
) -> BenchmarkResult:
    """Generate compatible artifacts using explicit optional runtime role bindings.

    Verification preflights isolation before paid generation. Scientific readiness
    remains needs_review until a curator installs an appropriate protocol.

    ``grounding=True`` (or a mapping of GroundingOptions fields) ties the draft to
    exact quotes from the paper, checks it, and lets the author model repair flagged
    lines a bounded number of times. A draft with remaining errors is ``blocked``.
    """
    from .grounded_authoring import GroundingOptions
    grounding = GroundingOptions.parse(grounding)
    from .runtime_config import get_context, load_runtime_config
    from .bundles import digest, write_draft_manifest, atomic_bytes, canonical_json, _read_regular_file
    from .generation import GenerationCheckpoint, pipeline_identity, task_output_lock, read_verification_data
    if runtime_config is not None and (model != "gpt-4o" or agent_model is not None or eval_model is not None):
        raise ValueError("With a runtime profile, set the author, agent and judge models in that profile")
    if paper_type is not None and paper_type not in PAPER_TYPES:
        raise ValueError(f"paper_type must be one of {PAPER_TYPES}, got {paper_type!r}")
    if verify:
        from .verify import EVAL_MODES, admit_execution_options
        if eval_mode not in EVAL_MODES:
            raise ValueError(f"eval_mode must be one of {EVAL_MODES}, got {eval_mode!r}")
    from .model_runs import durable_runtime_scope
    pdf_path = Path(pdf).resolve()
    if not pdf_path.is_file() or pdf_path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("PDF must be an existing file no larger than 32 MiB")
    with pdf_path.open("rb") as stream:
        source_bytes = stream.read(32 * 1024 * 1024 + 1)
    if len(source_bytes) > 32 * 1024 * 1024:
        raise ValueError("PDF changed beyond its input bound")
    effective_task_id = task_id or _slugify(pdf_path.stem)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", effective_task_id):
        raise ValueError("task_id must be a normalized identifier, not a path")
    template_bytes = _read_regular_file(Path(template), 8 * 1024 * 1024) if template else None
    if template_bytes is not None:
        try:
            template_bytes.decode("utf-8").format(research_question="", models_section="", datasets_section="",
                                                  budget_per_model=1000, constraints_section="")
        except (AttributeError, IndexError, KeyError, ValueError) as error:
            raise ValueError(f"Template cannot be filled in ({type(error).__name__}: {error}). Use only the documented "
                             "placeholders, and write a literal brace as {{ or }}") from error
    data_bytes = read_verification_data(Path(output_dir) / "tasks" / effective_task_id / "data") if verify else None
    data_identity = {name: digest(raw) for name, raw in data_bytes.items()} if data_bytes is not None else None
    resolved_config = load_runtime_config(runtime_config) if runtime_config is not None else None
    plan = {"pdf": str(pdf_path), "paper_sha256": digest(source_bytes), "research_question": research_question,
            "task_id": effective_task_id, "paper_type": paper_type, "model": model,
            "template": str(Path(template).resolve()) if template else None,
            "template_sha256": digest(template_bytes) if template_bytes is not None else None,
            "output_dir": str(Path(output_dir).resolve()), "validate_hf_loaders": validate_hf_loaders,
            "verify": verify, "eval_mode": eval_mode, "execution_options": execution_options,
            "verification_data": data_identity,
            "pipeline_sha256": pipeline_identity(), "runtime": resolved_config.to_dict() if resolved_config else None}
    if grounding is not None:
        plan["grounding"] = grounding.identity()
    if verify and executor is not None:
        # The image decides which libraries the agent's code finds; a resume must use the same one.
        from .executor_factory import executor_selection
        plan["executor"] = executor_selection(executor)
    if generation_run_id and resolved_config is None:
        raise ValueError("Generation resume requires the original explicit runtime profile")
    scope = durable_runtime_scope(resolved_config, api_key=api_key, runs_dir=model_runs_dir,
                                  run_id=generation_run_id, metadata=plan) if resolved_config is not None else nullcontext(get_context())
    with task_output_lock(Path(output_dir) / "tasks" / effective_task_id), scope as context:
        if context:
            for role in context.config.roles:
                context.resolve(role)
        if verify:
            admit_execution_options(execution_options)
            if context:
                for role in ("agent", "reference", "judge"):  # A role without a model would only fail after drafting.
                    context.resolve(role)
            from .executor_factory import build_executor
            image = context.config.execution.get("image", "python:3.11-slim") if context else "python:3.11-slim"
            executor = executor or build_executor(image=image)
            executor.preflight()
        checkpoint = (GenerationCheckpoint(Path(model_runs_dir) / "generation", context.budget_run_id, plan,
                                           resume=generation_run_id is not None,
                                           max_attempts=context.config.retry.get("max_attempts_per_step", 3))
                      if resolved_config is not None else None)
        snapshot = Path(output_dir).resolve() / ".paper2bench" / "sources" / (plan["paper_sha256"] + ".pdf")
        if snapshot.exists():
            if snapshot.is_symlink() or snapshot.stat().st_size > 32 * 1024 * 1024 or digest(snapshot.read_bytes()) != plan["paper_sha256"]:
                raise ValueError("Immutable source snapshot identity changed")
        else:
            atomic_bytes(snapshot, source_bytes)
        template_snapshot = None
        if template_bytes is not None:
            template_snapshot = Path(output_dir).resolve() / ".paper2bench/templates" / (plan["template_sha256"] + ".txt")
            if template_snapshot.exists():
                if digest(_read_regular_file(template_snapshot, 8 * 1024 * 1024)) != plan["template_sha256"]:
                    raise ValueError("Immutable template snapshot identity changed")
            else:
                atomic_bytes(template_snapshot, template_bytes)
        data_snapshot = None
        if data_bytes is not None:
            data_snapshot = Path(output_dir).resolve() / ".paper2bench/data" / digest(canonical_json(data_identity))
            prior_data = read_verification_data(data_snapshot)
            if prior_data is not None and any(name not in data_identity or digest(raw) != data_identity[name]
                                              for name, raw in prior_data.items()):
                raise ValueError("Immutable verification data snapshot identity changed")
            data_snapshot.mkdir(parents=True, exist_ok=True, mode=0o700)
            for name, raw in data_bytes.items():
                if prior_data is None or name not in prior_data:
                    atomic_bytes(data_snapshot / name, raw)
            actual_data = read_verification_data(data_snapshot)
            if actual_data is None or {name: digest(raw) for name, raw in actual_data.items()} != data_identity:
                raise ValueError("Immutable verification data snapshot identity changed")
        result = _run(pdf=snapshot, research_question=research_question, paper_type=paper_type,
                      # A receipt is also read from other folders, so it holds full paths.
                      api_key=api_key, output_dir=plan["output_dir"] if checkpoint else output_dir,
                      task_id=effective_task_id, model=model,
                      template=template_snapshot, validate_hf_loaders=validate_hf_loaders, verify=verify,
                      eval_mode=eval_mode, agent_model=agent_model, eval_model=eval_model,
                      executor=executor, execution_options=execution_options, checkpoint=checkpoint,
                      verification_data_dir=data_snapshot, grounding=grounding)
        result.pdf_path = pdf_path
        result.extras["source_snapshot"] = str(snapshot)
        if template_snapshot is not None:
            result.extras["template_snapshot"] = str(template_snapshot)
        if data_snapshot is not None:
            result.extras["verification_data_snapshot"] = str(data_snapshot)
            result.extras["verification_data_sha256"] = data_identity
        candidate = write_draft_manifest(result.config_path.parent,
                        dict(result.config, task_id=result.task_id, research_question=research_question),
                        source={"paper_sha256": plan["paper_sha256"]},
                        readiness=result.extras.get("grounding", {}).get("readiness", "needs_review"))
        result.extras["task_manifest_path"] = str(candidate)
        result.extras["readiness"] = result.extras.get("grounding", {}).get("readiness", "needs_review")
        if context:
            result.extras["runtime"] = context.config.to_dict()
            result.extras["model_budget"] = context.ledger.snapshot()
            result.extras["model_run_id"] = context.budget_run_id
        if checkpoint:
            result.extras.update(generation_checkpoint=str(checkpoint.path),
                                resumed_stages=list(checkpoint.cache_hits), cache_semantics="historical_artifact_reuse")
            from dataclasses import asdict
            serializable = asdict(result)
            for key in ("pdf_path", "tree_path", "config_path", "instruction_path", "instruction_gt_path"):
                serializable[key] = str(serializable[key])
            checkpoint.complete(serializable)
        return result


def resume_generation(run_id, *, model_runs_dir="./runs", runtime_config=None, api_key=None, executor=None):
    from .journal import RunJournal, JournalError
    from .generation import GenerationCheckpoint, pipeline_identity, task_output_lock, read_verification_data
    from .bundles import digest, _read_regular_file
    from .runtime_config import load_runtime_config
    # Reading only: opening a mistyped folder for writing would make a journal there.
    run_record = RunJournal(model_runs_dir, read_only=True).get(run_id)
    plan = run_record["spec"].get("generation")
    if run_record["spec"].get("kind") != "authoring" or not isinstance(plan, dict):
        raise JournalError("Run has no generation checkpoint")
    pdf_path = Path(plan["pdf"])
    if not pdf_path.is_file() or pdf_path.stat().st_size > 32 * 1024 * 1024 or digest(pdf_path.read_bytes()) != plan["paper_sha256"]:
        raise JournalError("Source paper changed since authoring")
    if pipeline_identity() != plan["pipeline_sha256"]:
        raise JournalError("Authoring software or prompts changed; create a new run")
    if plan.get("template") and digest(_read_regular_file(Path(plan["template"]), 8 * 1024 * 1024)) != plan["template_sha256"]:
        raise JournalError("Authoring template changed; create a new run")
    if plan["verify"]:
        current = read_verification_data(Path(plan["output_dir"]) / "tasks" / plan["task_id"] / "data")
        identity = {name: digest(raw) for name, raw in current.items()} if current is not None else None
        if identity != plan.get("verification_data"):
            raise JournalError("Authoring verification data changed; create a new run")
    if load_runtime_config(runtime_config or plan["runtime"]).to_dict() != plan["runtime"]:
        raise JournalError("Authoring runtime configuration changed; create a new run")
    with task_output_lock(Path(plan["output_dir"]) / "tasks" / plan["task_id"]):
        # The output lock also covers live controllers between model calls. A
        # settled budget alone cannot distinguish that interval from a crash.
        journal = RunJournal(model_runs_dir)
        run_record = journal.get(run_id)
        if run_record["state"] in {"cancelled", "cancellation_requested"}:
            raise JournalError("Cancelled authoring cannot resume")
        checkpoint = GenerationCheckpoint(Path(model_runs_dir) / "generation", run_id, plan, resume=True)
        checkpoint.ensure_resumable()
        completed = checkpoint.completed_result()
        if run_record["state"] in {"running", "reconciling"}:
            journal.recover_authoring(run_id)
            run_record = journal.get(run_id)
        if completed is not None:
            if run_record["state"] != "succeeded":
                attempt_id = journal.begin_attempt(run_id)
                journal.finish(run_id, attempt_id, "succeeded", {
                    "recovered_generation_checkpoint": True, "budget": run_record["budget"]})
            for key in ("pdf_path", "tree_path", "config_path", "instruction_path", "instruction_gt_path"):
                completed[key] = Path(completed[key])
            completed["extras"]["cache_semantics"] = "historical_artifact_reuse"
            return BenchmarkResult(**completed)
    if executor is None and plan.get("executor") is not None:
        from .executor_factory import build_executor
        from .runtime_config import runtime_scope
        with runtime_scope(plan["runtime"]):  # The profile's policy still decides which workers are allowed.
            executor = build_executor(selection=plan["executor"])
    return globals()["run"](pdf=plan["pdf"], research_question=plan["research_question"],
        paper_type=plan["paper_type"], model=plan["model"], task_id=plan["task_id"],
        output_dir=plan["output_dir"], template=plan["template"], validate_hf_loaders=plan["validate_hf_loaders"],
        verify=plan["verify"], eval_mode=plan["eval_mode"], execution_options=plan["execution_options"],
        runtime_config=runtime_config or plan["runtime"], api_key=api_key,
        model_runs_dir=model_runs_dir, generation_run_id=run_id, grounding=plan.get("grounding"), executor=executor)

"""Unified CLI for Paper2Bench.

Every command exits 0 on success, 1 when it ran and its check found problems, and
2 when it could not run: wrong use, bad input or a missing service. A mistake is
reported in one line on stderr; PAPER2BENCH_TRACEBACK=1 adds the full traceback.
"""

import argparse
import difflib
import os
import re
import shlex
import sys
import time
from pathlib import Path

from .cli_runtime import (dispatch, draft_is_clean, hosted_models, input_file, input_folder, input_pdf, input_text,
                          named_fields, number, output_file, output_folder, progress_on_stderr, register, say_unchecked, where)


def cmd_download(args):
    from .downloader import find_and_download
    output_folder("--output-dir", args.output_dir)
    result = find_and_download(
        query=args.query,
        task_id=args.task_id,
        output_dir=args.output_dir,
        auto=args.auto,
        max_results=args.max_results,
    )
    if result:
        print(f"\nPDF saved to: {result}")
    else:
        print("\nNo PDF downloaded.")
        sys.exit(1)


def cmd_parse(args):
    from .tree_parser import parse_paper_to_tree
    import json
    pdf_path = input_pdf("the file", args.pdf_path, links=False)
    output_path = output_file("--output", args.output or str(pdf_path.with_suffix("")) + "_tree.json", keep=[pdf_path], in_place=True)
    hosted_models(args)
    tree = parse_paper_to_tree(
        str(pdf_path), model=args.model,
        max_tokens=args.max_tokens, temperature=args.temperature,
    )
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tree, f, indent=2, ensure_ascii=False)
    print(f"Tree saved to {output_path}")


def cmd_classify(args):
    from .paper_classifier import classify_paper
    import json
    pdf_path = input_pdf("--pdf", args.pdf, links=False)
    if args.output:
        output_file("--output", args.output, keep=[pdf_path], in_place=True)
    hosted_models(args)
    with progress_on_stderr():
        result = classify_paper(str(pdf_path), model=args.model)
    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Classification saved to {args.output}", file=sys.stderr)


def cmd_extract(args):
    from .instruction_generator import extract_yaml_from_pdf
    import yaml
    pdf_path = input_pdf("--pdf", args.pdf, links=False)
    _saved_tree(args)
    output_path = output_file("--output", args.output, keep=[pdf_path, args.tree], in_place=True)
    hosted_models(args)
    yaml_content = extract_yaml_from_pdf(
        str(pdf_path),
        research_question=args.research_question,
        task_id=args.task_id,
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        tree_json_path=args.tree,
        paper_type=args.paper_type,
        validate_hf_loaders=not args.skip_hf_validation,
    )
    try:
        parsed = yaml.safe_load(yaml_content)
        if not isinstance(parsed, dict):
            raise ValueError("YAML did not parse to a dict")
    except Exception as e:
        print(f"[warn] LLM output may not be valid YAML: {e}")
    output_path.write_text(yaml_content, encoding="utf-8")
    print(f"\nConfig saved to {output_path}")


def cmd_render(args):
    from .instruction_generator import render_instruction
    config = named_fields("--config", args.config, input_text("--config", args.config))
    if not config.get("research_question"):
        raise ValueError(f"--config {args.config} has no research_question")
    _checked_template(args)
    output_path = output_file("--output", args.output, keep=[args.config, args.template], in_place=True)
    try:
        instruction = render_instruction(config, template_path=args.template)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(f"--config {args.config} has a field in the wrong form: {error}") from error
    output_path.write_text(instruction, encoding="utf-8")
    print(f"instruction.txt saved to {output_path}")


def _saved_tree(args):
    """Refuse a mistyped --tree. The later steps would only warn, and then pay for a call without it."""
    if args.tree is not None:
        named_fields("--tree", args.tree, input_text("--tree", args.tree))


def _checked_template(args):
    """Refuse a template that cannot be filled in, before the steps that lead up to it are paid for."""
    from string import Formatter
    if args.template is None:
        return
    known = {"research_question", "models_section", "datasets_section", "budget_per_model", "constraints_section"}
    text = input_text("--template", args.template)
    try:
        used = {re.split(r"[.\[]", name)[0] for _, name, _, _ in Formatter().parse(text) if name is not None}
    except ValueError as error:
        raise ValueError(f"--template {args.template}: {error}; write {{{{ and }}}} for plain braces") from error
    if used - known:
        raise ValueError(f"--template {args.template} uses {{{sorted(used - known)[0]}}}; the placeholders are "
                         f"{', '.join(sorted(known))}. Write {{{{ and }}}} for plain braces")


def cmd_plan(args):
    from .plan_generator import generate_supplementary_plan, build_instruction_gt
    base_instruction = input_text("--instruction", args.instruction)
    pdf_path = input_pdf("--pdf", args.pdf, links=False)
    _saved_tree(args)
    output_path = output_file("--output", args.output, keep=[args.instruction, pdf_path, args.tree], in_place=True)
    hosted_models(args)
    supplement = generate_supplementary_plan(
        str(pdf_path),
        base_instruction=base_instruction,
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        tree_json_path=args.tree,
    )
    instruction_gt = build_instruction_gt(base_instruction, supplement)
    output_path.write_text(instruction_gt, encoding="utf-8")
    print(f"\ninstruction_gt.txt saved to {output_path}")


def cmd_specextract(args):
    from .paper_spec import extract_paper_spec
    import json

    pdf_path = input_pdf("--pdf", args.pdf, links=False)
    output_path = output_file("--output", args.output, keep=[pdf_path], in_place=True)
    hosted_models(args)
    spec = extract_paper_spec(
        str(pdf_path),
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )

    output_path.write_text(
        json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(f"\nPaper spec saved to {output_path}")


def cmd_generate(args):
    from .benchmark_generator import generate_variants
    import json

    spec_path = Path(args.spec)
    named_fields("--spec", spec_path, input_text("--spec", spec_path))
    pdf_path = input_pdf("--pdf", args.pdf, links=False)
    output_dir = output_folder("--output-dir", args.output_dir)
    earlier = [path for path in (output_dir / "instances.json", *output_dir.glob("*/metadata.json")) if os.path.lexists(path)]
    if earlier:  # They would stand beside the new variants and be counted with them.
        raise ValueError(f"--output-dir {output_dir} holds variants of an earlier run, such as {earlier[-1]}; "
                         "give a new folder with -o, or move the whole folder away")
    hosted_models(args)
    instances = generate_variants(
        str(spec_path),
        str(pdf_path),
        paper_type=args.paper_type,
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Write the full manifest
    manifest_path = output_dir / "instances.json"
    manifest_path.write_text(
        json.dumps(instances, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(f"\nManifest saved to {manifest_path}")

    # Write each instance's instruction as a separate file
    clean_count = 0
    leaked_count = 0
    unknown_count = 0
    written = set()
    for number, inst in enumerate(instances, 1):
        inst_id = inst.get("id", "unknown")
        # The ID names a folder: an odd one could lead out of it, and a repeated one would replace another variant.
        usable = isinstance(inst_id, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", inst_id)
        if not usable or inst_id.lower() in written or os.path.lexists(output_dir / inst_id):
            kind = "an unusable" if not usable else "a repeated" if inst_id.lower() in written else "an already taken"
            print(f"  [warn] variant {number} has {kind} ID, {inst_id!r}, and gets no folder; it is saved in {manifest_path}")
            continue
        written.add(inst_id.lower())
        inst_dir = output_dir / inst_id
        inst_dir.mkdir(parents=True, exist_ok=True)

        # instruction.txt (rendered from task_config by the generator)
        (inst_dir / "instruction.txt").write_text(
            inst.get("instruction", ""), encoding="utf-8",
        )
        # task_config.yaml -- the resource spec used to render the instruction
        cfg = inst.get("task_config")
        if cfg:
            try:
                import yaml as _yaml
                (inst_dir / "task_config.yaml").write_text(
                    _yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8",
                )
                from .bundles import write_draft_manifest
                write_draft_manifest(inst_dir, dict(cfg, task_id=inst_id))
            except Exception as e:
                print(f"  [{inst_id}] failed to write task_config.yaml: {e}")
        # metadata.json (everything except the rendered instruction text)
        meta = {k: v for k, v in inst.items() if k != "instruction"}
        (inst_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8",
        )

        leaked = inst.get("leakage_check", {}).get("leaked")
        if leaked is True:
            leaked_count += 1
        elif leaked is False:
            clean_count += 1
        else:
            unknown_count += 1

    print(f"\n{len(written)} of {len(instances)} instance(s) written to {output_dir}/")
    print(f"  No leak detected (advisory): {clean_count}  |  Leaked: {leaked_count}  |  Ungraded: {unknown_count}")
    if leaked_count or unknown_count:
        print("  [warn] Leaked or ungraded instances require review or regeneration.")
    return 0 if instances and len(written) == len(instances) else 1


def _verdict(metrics):
    """The score and PASS or FAIL. A judge whose answer could not be read leaves no score."""
    judge = metrics.get("eval_mode") == "llm_judge"
    score = metrics.get("score" if judge else "f1")
    shown = "not scored" if score is None else f"score={score}/100" if judge else f"F1={score:.1f}%"
    return f"{shown} ({'PASS' if metrics['pass'] else 'FAIL'})"


def _reference_conclusion(value):
    """The text of --ground-truth, or the content of the file it names.

    A mistyped path must not be scored as if it were the conclusion itself.
    """
    if not os.path.exists(value):  # False, too, for text longer than a file name can be.
        if re.fullmatch(r"\S*[/\\]\S*|\S+\.[A-Za-z]\w{0,4}|.*[/\\].*\.(?:txt|md|json|ya?ml)", value.strip()):
            raise ValueError(f"--ground-truth {value} looks like a file, and there is none; "
                             "give an existing file or write the conclusion as a sentence")
        text = value
    else:
        text = input_text("--ground-truth", value).strip()
    if not text.strip():
        raise ValueError("--ground-truth holds no text")
    return text


def cmd_verify(args):
    from .verify import verify_instruction_gt
    import json

    instruction_gt_path = input_file("--instruction-gt", args.instruction_gt)
    pdf_path = input_pdf("--pdf", args.pdf, links=False)
    gt_text = _reference_conclusion(args.ground_truth) if args.ground_truth is not None else None
    if args.data_dir is not None:
        input_folder("--data-dir", args.data_dir)
    output_path = output_file("--output", args.output, keep=[instruction_gt_path, pdf_path], in_place=True)
    hosted_models(args)
    metrics = verify_instruction_gt(
        str(instruction_gt_path),
        str(pdf_path),
        data_dir=args.data_dir,
        agent_model=args.agent_model,
        eval_model=args.eval_model,
        max_turns=args.max_turns,
        ground_truth=gt_text,
        research_question=args.research_question or "",
        eval_mode=args.eval_mode,
        data_files=args.data_file,
        executor=_executor(args),
        execution_options={"timeout_seconds": args.code_timeout},
    )

    # Persist results
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nVerification: {_verdict(metrics)}")
    print(f"Verification results saved to {output_path}")

    return 0 if metrics["pass"] else 1


def _run_pipeline_for_rq(
    pdf_path, task_id, rq_text, tree_json_path, tasks_dir, args, subtree=None,
    paper_type="llm_evaluation",
):
    """Run steps 3-6 (extract → render → plan → verify) for a single research question.

    When *subtree* is provided the per-RQ subtree JSON is written next to the
    main tree so that downstream LLM calls only see the relevant branch.
    """
    from .instruction_generator import extract_yaml_from_pdf, render_instruction
    from .plan_generator import generate_supplementary_plan, build_instruction_gt
    import json
    import yaml

    tasks_dir = Path(tasks_dir)
    tasks_dir.mkdir(parents=True, exist_ok=True)

    # If a subtree was given, persist it so extract/plan prompts see only this RQ
    if subtree is not None:
        rq_tree_path = str(tasks_dir / "subtree.json")
        Path(rq_tree_path).write_text(
            json.dumps(subtree, indent=2, ensure_ascii=False), encoding="utf-8",
        )
    else:
        rq_tree_path = tree_json_path

    # Step 3: Extract YAML
    print(f"\n{'='*50}\nStep 3: Extracting task config YAML (paper_type={paper_type})\n{'='*50}")
    yaml_path = str(tasks_dir / "task_config.yaml")
    yaml_content = extract_yaml_from_pdf(
        pdf_path,
        research_question=rq_text,
        task_id=task_id,
        model=args.model,
        tree_json_path=rq_tree_path,
        paper_type=paper_type,
        validate_hf_loaders=not getattr(args, "skip_hf_validation", False),
    )
    from .generation import DraftFiles
    draft_files = DraftFiles(tasks_dir)

    # Validate YAML
    try:
        config = yaml.safe_load(yaml_content)
        if not isinstance(config, dict):
            raise ValueError("YAML did not parse to a dict")
    except Exception as e:
        yaml_path = str(draft_files.write_unusable(yaml_content))
        print(f"Config saved to {yaml_path}")
        print(f"[warn] YAML may need manual editing: {e}")
        print(f"Edit {yaml_path} then run: paper2bench render --config {yaml_path} -o {tasks_dir}/instruction.txt")
        return None

    draft_files.write("task_config.yaml", yaml_content)
    print(f"Config saved to {yaml_path}")

    # Step 4: Render instruction.txt
    print(f"\n{'='*50}\nStep 4: Rendering instruction.txt\n{'='*50}")
    instruction_path = tasks_dir / "instruction.txt"
    instruction = render_instruction(config, template_path=args.template)
    draft_files.write("instruction.txt", instruction)
    print(f"instruction.txt saved to {instruction_path}")

    # Step 5: Generate instruction_gt.txt
    print(f"\n{'='*50}\nStep 5: Generating instruction_gt.txt\n{'='*50}")
    supplement = generate_supplementary_plan(
        pdf_path,
        base_instruction=instruction,
        model=args.model,
        tree_json_path=rq_tree_path,
    )
    instruction_gt = build_instruction_gt(instruction, supplement)
    gt_path = tasks_dir / "instruction_gt.txt"
    (tasks_dir / "verify_results.json").unlink(missing_ok=True)  # It is about the draft replaced here.
    draft_files.write("instruction_gt.txt", instruction_gt)
    print(f"instruction_gt.txt saved to {gt_path}")

    from .bundles import write_draft_manifest, digest
    write_draft_manifest(tasks_dir, dict(config, task_id=task_id, research_question=rq_text),
                         source={"paper_sha256": digest(Path(pdf_path).read_bytes())})

    # Step 6: (optional) Verify instruction_gt.txt
    metrics = None
    if args.verify:
        from .verify import verify_instruction_gt
        print(f"\n{'='*50}\nStep 6: Verifying instruction_gt.txt\n{'='*50}")
        verify_output = tasks_dir / "verify_results.json"
        metrics = verify_instruction_gt(
            str(gt_path),
            pdf_path,
            data_dir=str(tasks_dir / "data") if (tasks_dir / "data").exists() else None,
            agent_model=args.model,
            eval_model=args.model,
            research_question=rq_text,
            eval_mode=getattr(args, "eval_mode", "claim_f1"),
            executor=_executor(args),
            execution_options={"timeout_seconds": args.code_timeout},
        )
        verify_output.write_text(
            json.dumps(metrics, indent=2), encoding="utf-8",
        )
        print(f"Verification results saved to {verify_output}")

    return {
        "task_id": task_id,
        "rq": rq_text,
        "yaml": yaml_path,
        "instruction": str(instruction_path),
        "instruction_gt": str(gt_path),
        "verify": metrics,
    }


def cmd_run(args):
    """Full pipeline: download/locate PDF -> parse -> extract -> render -> plan."""
    # Refuse what cannot work before a paper is downloaded or a model is paid.
    if args.split_rqs:
        if args.ground:
            raise ValueError("--ground works on one research question at a time; run it without --split-rqs")
        if args.research_question:
            print("[note] --research-question is not used with --split-rqs", file=sys.stderr)
    elif not args.research_question:
        raise ValueError("--research-question is required unless --split-rqs is used")
    if not args.ground and (args.requirements is not None or args.max_repairs is not None):
        raise ValueError(f"{'--requirements' if args.requirements is not None else '--max-repairs'} is only used together with --ground")
    if args.requirements is not None:
        input_file("--requirements", args.requirements, links=False)
    _checked_template(args)
    if args.pdf is not None:
        input_pdf("--pdf", args.pdf)
    elif not args.query.strip():
        raise ValueError("--query is empty; give the title of the paper")
    output_folder("--output-dir", args.output_dir)
    hosted_models(args)
    if args.split_rqs:
        return _run_steps(args)
    with progress_on_stderr():
        result = _run_steps(args)
    if isinstance(result, int):
        return result
    import json
    shown = {"task_id": result.task_id, "instruction": str(result.instruction_path),
             "reference_plan": str(result.instruction_gt_path)}
    if result.verify_metrics is not None:
        shown["verify"] = {key: result.verify_metrics[key] for key in ("pass", "eval_mode", "f1", "score", "evaluation_status")
                           if key in result.verify_metrics}
        shown["verify"]["results"] = str(result.instruction_gt_path.parent / "verify_results.json")
    print(json.dumps({**shown, "extras": result.extras}, indent=2))
    problems = []
    if not draft_is_clean(result.extras):
        problems.append(f"its check against the paper is not clean, see {result.extras['grounding']['files']['report_markdown']}")
    if result.verify_metrics is not None and not result.verify_metrics["pass"]:
        problems.append(f"it did not pass verification, {_verdict(result.verify_metrics)}, see {shown['verify']['results']}")
    if problems:
        print(f"paper2bench run: the draft was written, but {' and '.join(problems)}", file=sys.stderr)
    if not args.ground:
        say_unchecked("run", result.instruction_path, "Add --ground to check it.")
    return 1 if problems else 0


def _run_steps(args):
    from .downloader import find_and_download
    from .tree_parser import parse_paper_to_tree, extract_rqs_from_tree
    import json

    out = Path(args.output_dir)
    task_id = args.task_id
    papers_dir = out / "papers"
    trees_dir = out / "trees"

    # Step 1: Get PDF (either from local path or arXiv search)
    if args.pdf:
        pdf_path = str(Path(args.pdf).resolve())
        print(f"\n{'='*50}\nStep 1: Using local PDF\n{'='*50}")
        print(f"  {pdf_path}")
    else:
        print(f"\n{'='*50}\nStep 1: Downloading paper from arXiv\n{'='*50}")
        pdf_path = find_and_download(
            query=args.query,
            task_id=task_id,
            output_dir=str(papers_dir),
            auto=args.auto,
        )
        if not pdf_path:
            print("paper2bench run: no paper was downloaded; try other words in --query, or give the file with --pdf", file=sys.stderr)
            return 1

    if not args.split_rqs:
        from .api import run as generate
        from .runtime_config import get_context
        context = get_context()
        grounding = None
        if args.ground:
            grounding = {"max_repairs": 2 if args.max_repairs is None else args.max_repairs}
            if args.requirements:
                grounding["requirements"] = args.requirements
        result = generate(pdf=pdf_path, research_question=args.research_question,
                          paper_type=args.paper_type, output_dir=out, task_id=task_id,
                          model=args.model, template=args.template,
                          validate_hf_loaders=not args.skip_hf_validation, verify=args.verify,
                          eval_mode=args.eval_mode, runtime_config=context.config if context else None,
                          executor=_executor(args) if args.verify else None,
                          execution_options={"timeout_seconds": args.code_timeout},
                          model_runs_dir=args.model_runs_dir, grounding=grounding)
        return result

    # Step 2: Parse tree
    print(f"\n{'='*50}\nStep 2: Parsing problem tree\n{'='*50}")
    trees_dir.mkdir(parents=True, exist_ok=True)
    tree_path = str(trees_dir / f"{task_id}_tree.json")
    tree = parse_paper_to_tree(pdf_path, model=args.model)
    with open(tree_path, "w", encoding="utf-8") as f:
        json.dump(tree, f, indent=2, ensure_ascii=False)
    print(f"Tree saved to {tree_path}")

    # Step 2b: Classify paper type (drives extraction prompt + template)
    if args.paper_type:
        paper_type = args.paper_type
        print(f"\n[classify] Using user-specified paper_type: {paper_type}")
    else:
        from .paper_classifier import classify_paper
        print(f"\n{'='*50}\nStep 2b: Classifying paper type\n{'='*50}")
        classification = classify_paper(pdf_path, model=args.model)
        paper_type = classification["type"]
        print(f"[classify] type={paper_type}  confidence={classification.get('confidence')}")
        print(f"[classify] rationale: {classification.get('rationale')}")

    # ----- combined (default) vs split-rqs mode -----
    if not args.split_rqs and not args.research_question:
        sys.exit("--research-question is required unless --split-rqs is used.")

    if args.split_rqs:
        rqs = extract_rqs_from_tree(tree, polish_model=args.model)
        if not rqs:
            print("paper2bench run: no research question was found in the paper; give one with --research-question instead of --split-rqs",
                  file=sys.stderr)
            return 1
        print(f"\n[split-rqs] Found {len(rqs)} research question(s). "
              "Generating separate tasks per RQ.\n")

        results = []
        for rq in rqs:
            rq_label = f"rq{rq['index']}"
            sub_task_id = f"{task_id}_{rq_label}"
            sub_tasks_dir = out / "tasks" / sub_task_id
            print(f"\n{'#'*50}")
            print(f"# {sub_task_id}: {rq['rq_text'][:70]}")
            print(f"{'#'*50}")
            result = _run_pipeline_for_rq(
                pdf_path, sub_task_id, rq["rq_text"],
                tree_path, sub_tasks_dir, args,
                subtree=rq["subtree"],
                paper_type=paper_type,
            )
            if result:
                results.append(result)

        # Summary
        print(f"\n{'='*50}\nPipeline complete for: {task_id} "
              f"({len(results)} RQ task(s))\n{'='*50}")
        print(f"  PDF:   {pdf_path}")
        print(f"  Tree:  {tree_path}")
        for r in results:
            v = f"  {_verdict(r['verify'])}" if r["verify"] is not None else ""
            print(f"  [{r['task_id']}] {r['instruction_gt']}{v}")
        if len(results) < len(rqs):
            print(f"  [warn] {len(rqs) - len(results)} of {len(rqs)} research questions produced no complete task; see the messages above")
        if results:
            say_unchecked("run", "each instruction.txt", "To check one, run its question with --research-question and --ground.", drafts="the drafts were")
        return 1 if len(results) < len(rqs) or any(r["verify"] is not None and not r["verify"]["pass"] for r in results) else 0
    else:
        # Combined mode -- all RQs in one prompt (original behaviour)
        tasks_dir = out / "tasks" / task_id
        result = _run_pipeline_for_rq(
            pdf_path, task_id, args.research_question,
            tree_path, tasks_dir, args,
            paper_type=paper_type,
        )

        print(f"\n{'='*50}\nPipeline complete for: {task_id}\n{'='*50}")
        print(f"  PDF:              {pdf_path}")
        print(f"  Tree:             {tree_path}")
        if result:
            print(f"  Config:           {result['yaml']}")
            print(f"  instruction.txt:  {result['instruction']}")
            print(f"  instruction_gt:   {result['instruction_gt']}")
            if result["verify"] is not None:
                status = "PASS" if result["verify"]["pass"] else "FAIL"
                if result['verify'].get('eval_mode') == 'llm_judge':
                    print(f"  Verify score:     {result['verify']['score']}/100 ({status})")
                else:
                    print(f"  Verify F1:        {result['verify']['f1']:.1f}% ({status})")


def _executor(args):
    from .executor_factory import build_executor
    return build_executor(image=getattr(args, "execution_image", None))


# The order in which the top-level help shows the commands. One that is missing here is listed under "Other".
_GROUPS = (
    ("Start here", ("doctor", "run", "check-draft", "build-task")),
    ("Make one task step by step", ("download", "parse", "classify", "extract", "render", "plan", "verify")),
    ("Make a family of new problems from a paper", ("specextract", "generate")),
    ("Find evidence in a paper", ("index", "select-context", "evidence-extract")),
    ("Package, check and run a finished task", ("validate", "export", "execute", "validate-protocol", "calibrate")),
    ("Follow a recorded run", ("runs", "status", "resume", "reproduce", "cancel", "reconcile")),
)
_EPILOG = """\
New here? Check the setup, then draft a task from a paper:
  paper2bench doctor
  paper2bench run --pdf paper.pdf --task-id my_task --research-question "Does X improve Y?"

'paper2bench COMMAND --help' shows the options of one command.
Exit codes: 0 success, 1 the check found problems, 2 wrong use or bad input.
Set PAPER2BENCH_TRACEBACK=1 to see the full Python traceback of an error."""


class _Parser(argparse.ArgumentParser):
    """Report a wrong option in one line and point to the help, instead of printing all of it."""

    commands = None

    def error(self, message):
        unknown = re.match(r"argument COMMAND: invalid choice: '?([^' ]*)", message)
        if unknown and self.commands:
            close = difflib.get_close_matches(unknown[1], self.commands.choices, 1)
            message = f"there is no command '{unknown[1]}'" + (f"; did you mean '{close[0]}'?" if close else "")
        message = _one_line(message)
        self.exit(2, f"{self.prog}: {message}{'' if message.endswith('?') else '.'} See '{self.prog} --help'.\n")

    def format_help(self):
        if self.commands is None:
            return super().format_help()
        purpose = {action.dest: action.help for action in self.commands._choices_actions}
        listed = {name for _, names in _GROUPS for name in names}
        groups = [*_GROUPS, ("Other", [name for name in purpose if name not in listed])]
        lines = ["usage: paper2bench COMMAND [options]", "       paper2bench --version", "", self.description]
        for title, names in groups:
            if names:
                lines += ["", f"{title}:"] + [f"  {name:<18} {purpose[name]}" for name in names]
        return "\n".join([*lines, "", _EPILOG]) + "\n"


def _one_line(text):
    return _hide_keys(" ".join(str(text).split()))


def _hide_keys(text):
    """Take out the value of every key in the environment and anything else that looks like a key."""
    for name, value in os.environ.items():
        if len(value) >= 8 and re.search(r"(?:KEY|TOKEN|SECRET|PASSWORD)$", name.upper()):
            text = text.replace(value, f"[{name}]")
    return re.sub(r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{24,}|gh[pousr]_[A-Za-z0-9]{24,}|github_pat_\w{24,}|AIza[\w-]{24,})",
                  "[hidden key]", text)


def _explain(error, args):
    """Say in one line what went wrong and, where it is known, what to do next."""
    import sqlite3
    import traceback
    import yaml
    from .executors.docker import ExecutionUnavailable
    from .providers import ProviderError
    text = str(error) or type(error).__name__
    paper = next((getattr(args, name) for name in ("pdf", "pdf_path", "paper") if getattr(args, name, None)), "the PDF")
    rejected = re.search(r"PDF parser rejected the input: (\w+)", text)
    if isinstance(error, OSError) and error.strerror:
        text = f"{error.filename}: {error.strerror}" if error.filename else error.strerror
    elif isinstance(error, ImportError):
        text = f"{error}; install the package with its dependencies: python -m pip install -e ."
    elif rejected and rejected[1] == "ModuleNotFoundError":
        text = "PyMuPDF, which reads PDFs, is not installed; run: python -m pip install pymupdf"
    elif rejected:
        text = f"{paper} cannot be read: " + {
            "encrypted_pdf": "it needs a password; save a copy without one", "page_limit": "it has more pages than the limit",
            "text_limit": "it holds more text than the limit"}.get(rejected[1], f"it is damaged or not a real PDF ({rejected[1]})")
    elif re.match(r"No text (?:could be )?extracted", text):
        text = f"{paper} holds no text; a scanned paper needs text recognition (OCR) first"
    elif isinstance(error, ExecutionUnavailable) and "docker pull" not in text:  # Docker runs; the image is missing.
        text += "; start Docker, then check with: paper2bench doctor --execution"
    elif isinstance(error, ProviderError) and error.code in {"unavailable_model", "authentication"} and not error.not_sent:
        names = [getattr(args, name) for name in ("model", "agent_model", "eval_model") if getattr(args, name, None)]
        used = "the models in the runtime profile" if args.runtime_config or os.environ.get("PAPER2BENCH_RUNTIME_CONFIG") else ", ".join(dict.fromkeys(names))
        text += f"; check the {'model name' if error.code == 'unavailable_model' else 'API key'} for {used}"
    elif not isinstance(error, (ValueError, RuntimeError, OSError, EOFError, sqlite3.Error, yaml.YAMLError)):
        frame = traceback.extract_tb(error.__traceback__)[-1]
        text = (f"unexpected {type(error).__name__} in {Path(frame.filename).name} line {frame.lineno}: {error}. "
                "Set PAPER2BENCH_TRACEBACK=1 and run it again for the details")
    place = where(error.__cause__, text)
    if not isinstance(error, yaml.YAMLError) and place not in text:
        text += place
    return _one_line(text)


def _left_behind(args, started):
    """Name a run that this command recorded before it stopped, and how to go on with it."""
    from .journal import RunJournal
    root = args.runs_dir if args.command in {"execute", "resume", "reproduce"} else args.model_runs_dir
    try:
        if not (Path(root) / "runs.sqlite3").is_file():
            return ""
        journal = RunJournal(root, read_only=True)
        new = [run["id"] for run in journal.summaries() if run["parent_run"] is None and run["created"] >= started]
        if not new and args.command != "resume":
            return ""
        run = journal.get(new[-1] if new else args.run)
    except Exception:  # Advice only. It must never hide the error that it goes with.
        return ""
    state, authoring = run["state"], run["spec"].get("kind") == "authoring"
    if state in {"failed", "blocked"} and (not authoring or run["spec"].get("generation")):
        action = "resume"
    elif state in {"reconciling", "running"}:
        action = "reconcile"
    else:
        return ""
    if action == args.command:  # It has just failed, and would fail in the same way.
        return ""
    return f"The run is recorded as {state}. Next: paper2bench {action} --run {run['id']} --runs-dir {shlex.quote(str(root))}"


def build_parser():
    from . import __version__
    parser = _Parser(
        prog="paper2bench",
        description="Paper2Bench turns a research paper into a scored benchmark task.",
    )
    parser.add_argument("--version", action="version", version=f"paper2bench {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND", prog="paper2bench")
    parser.commands = subparsers

    # --- download ---
    dl = subparsers.add_parser("download", help="Search arXiv and download a paper PDF")
    dl.add_argument("query", help="Paper title and/or author names, or an arXiv ID or address")
    dl.add_argument("--task-id", required=True, help="Task ID for naming the PDF")
    dl.add_argument("-o", "--output-dir", default="./papers", help="Output directory")
    dl.add_argument("--auto", action="store_true", help="Auto-select first result")
    dl.add_argument("--max-results", type=number(1, 100), default=5)
    dl.set_defaults(func=cmd_download)

    # --- parse ---
    ps = subparsers.add_parser("parse", help="Parse a paper PDF into a problem tree")
    ps.add_argument("pdf_path", help="Path to the paper PDF")
    ps.add_argument("-o", "--output", default=None, help="Output JSON path")
    ps.add_argument("--model", default="gpt-4o")
    ps.add_argument("--max-tokens", type=number(1), default=16384)
    ps.add_argument("--temperature", type=number(0, 2, kind=float), default=0.0)
    ps.set_defaults(func=cmd_parse)

    # --- classify ---
    cl = subparsers.add_parser("classify", help="Classify a paper into a benchmark archetype")
    cl.add_argument("--pdf", required=True)
    cl.add_argument("--model", default="gpt-4o")
    cl.add_argument("-o", "--output", default=None, help="Optional JSON output path")
    cl.set_defaults(func=cmd_classify)

    # --- extract ---
    ex = subparsers.add_parser("extract", help="Extract task config YAML from a paper PDF")
    ex.add_argument("--pdf", required=True)
    ex.add_argument("--research-question", required=True)
    ex.add_argument("--task-id", required=True)
    ex.add_argument("--tree", default=None, help="Optional problem tree JSON")
    ex.add_argument("--model", default="gpt-4o")
    ex.add_argument("--max-tokens", type=number(1), default=4096)
    ex.add_argument("--temperature", type=number(0, 2, kind=float), default=0.0)
    ex.add_argument("--paper-type", default="llm_evaluation",
                     choices=["llm_evaluation", "novel_architecture", "empirical_study"],
                     help="Benchmark archetype (defaults to llm_evaluation)")
    ex.add_argument("--skip-hf-validation", action="store_true",
                     help="Skip HuggingFace loader verification")
    ex.add_argument("-o", "--output", required=True)
    ex.set_defaults(func=cmd_extract)

    # --- render ---
    rn = subparsers.add_parser("render", help="Render YAML config into instruction.txt")
    rn.add_argument("--config", required=True)
    rn.add_argument("--template", default=None, help="Custom template file")
    rn.add_argument("-o", "--output", required=True)
    rn.set_defaults(func=cmd_render)

    # --- plan ---
    pl = subparsers.add_parser("plan", help="Generate instruction_gt.txt from instruction.txt + PDF")
    pl.add_argument("--instruction", required=True, help="Path to instruction.txt")
    pl.add_argument("--pdf", required=True)
    pl.add_argument("--tree", default=None)
    pl.add_argument("--model", default="gpt-4o")
    pl.add_argument("--max-tokens", type=number(1), default=16384)
    pl.add_argument("--temperature", type=number(0, 2, kind=float), default=0.0)
    pl.add_argument("-o", "--output", required=True)
    pl.set_defaults(func=cmd_plan)

    # --- verify ---
    vf = subparsers.add_parser("verify", help="Verify instruction_gt.txt by running an agent and checking F1 >= 80")
    vf.add_argument("--instruction-gt", required=True, help="Path to instruction_gt.txt")
    vf.add_argument("--pdf", required=True, help="Path to the paper PDF")
    vf.add_argument("--data-dir", default=None, help="Directory with task data files")
    vf.add_argument("--ground-truth", default=None, help="Ground-truth conclusion text or file path (auto-extracted from PDF if omitted)")
    vf.add_argument("--agent-model", default="gpt-4o", help="Model for the agent")
    vf.add_argument("--eval-model", default="gpt-4o", help="Model for evaluation")
    vf.add_argument("--max-turns", type=number(1, 1000), default=30, help="Max agent turns")
    vf.add_argument("--eval-mode", default="claim_f1",
                     choices=["claim_f1", "llm_judge"],
                     help="Evaluation method: claim_f1 (precision/recall/F1 via claim "
                          "decomposition, default) or llm_judge (single-call rubric scoring)")
    vf.add_argument("--research-question", default=None,
                     help="Research question (used by llm_judge mode for context)")
    vf.add_argument("-o", "--output", default="./verify_results.json", help="Output JSON path")
    vf.set_defaults(func=cmd_verify)

    # --- specextract ---
    se = subparsers.add_parser("specextract",
                               help="Extract 7-component paper specification from a PDF")
    se.add_argument("--pdf", required=True, help="Path to the paper PDF")
    se.add_argument("--model", default="gpt-4o")
    se.add_argument("--max-tokens", type=number(1), default=16384)
    se.add_argument("--temperature", type=number(0, 2, kind=float), default=0.0)
    se.add_argument("-o", "--output", required=True, help="Output JSON path for paper spec")
    se.set_defaults(func=cmd_specextract)

    # --- generate ---
    gn = subparsers.add_parser("generate",
                               help="Generate benchmark variant instances from a paper spec")
    gn.add_argument("--spec", required=True, help="Path to paper spec JSON (from specextract)")
    gn.add_argument("--pdf", required=True, help="Path to the paper PDF")
    gn.add_argument("--paper-type", default=None,
                     choices=["llm_evaluation", "novel_architecture", "empirical_study"],
                     help="Skip auto-classification and force a benchmark archetype")
    gn.add_argument("--model", default="gpt-4o")
    gn.add_argument("--max-tokens", type=number(1), default=16384)
    gn.add_argument("--temperature", type=number(0, 2, kind=float), default=0.3)
    gn.add_argument("-o", "--output-dir", default="./variants", help="New folder for the instances; one with an earlier run is refused")
    gn.set_defaults(func=cmd_generate)

    # --- run (full pipeline) ---
    rp = subparsers.add_parser("run", help="Run full pipeline: PDF -> parse -> extract -> render -> plan")
    rp.add_argument("--task-id", required=True)
    paper = rp.add_mutually_exclusive_group(required=True)
    paper.add_argument("--pdf", default=None, help="Path to a local PDF (skips download)")
    paper.add_argument("--query", default=None, help="Paper title and/or author names, or an arXiv ID or address (downloads the PDF)")
    rp.add_argument("--research-question", default=None,
                     help="Research question (required unless --split-rqs is used)")
    rp.add_argument("--output-dir", default="./output", help="Base output directory")
    rp.add_argument("--model", default="gpt-4o")
    rp.add_argument("--template", default=None, help="Custom instruction template")
    rp.add_argument("--auto", action="store_true", help="Auto-select first arXiv result")
    rp.add_argument("--paper-type", default=None,
                     choices=["llm_evaluation", "novel_architecture", "empirical_study"],
                     help="Skip auto-classification and force a benchmark archetype")
    rp.add_argument("--skip-hf-validation", action="store_true",
                     help="Skip HuggingFace loader verification in the extract step")
    rp.add_argument("--split-rqs", action="store_true",
                     help="Generate a separate task per research question instead of one combined task")
    rp.add_argument("--ground", action="store_true",
                     help="Tie the draft to exact quotes from the paper, check it, and repair flagged lines")
    rp.add_argument("--max-repairs", type=number(0, 3), default=None,
                     help="Repair rounds allowed with --ground (default: 2)")
    rp.add_argument("--requirements", default=None,
                     help="Reviewed requirements JSON to use with --ground instead of a new extraction")
    rp.add_argument("--verify", action="store_true", help="Run verification step (requires computer-executable experiments)")
    rp.add_argument("--eval-mode", default="claim_f1",
                     choices=["claim_f1", "llm_judge"],
                     help="Verification evaluator: claim_f1 (default) or llm_judge")
    rp.set_defaults(func=cmd_run)

    register(subparsers)
    for action in subparsers._choices_actions:
        subparsers.choices[action.dest].description = action.help
    return parser


def main(argv=None):
    raw_arguments = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    if not raw_arguments:
        parser.exit(2, parser.format_help())
    args = parser.parse_args(raw_arguments)
    started = time.time()
    try:
        if (args.runtime_config or os.environ.get("PAPER2BENCH_RUNTIME_CONFIG")) and any(
                a.split("=", 1)[0] in {"--model", "--agent-model", "--eval-model"} for a in raw_arguments):
            source = "--runtime-config" if args.runtime_config else "PAPER2BENCH_RUNTIME_CONFIG"
            raise ValueError(f"{source} gives a runtime profile; set the model of each role there, and leave out "
                             "--model, --agent-model and --eval-model")
        # Validate path-like task IDs before legacy output directories are created.
        if hasattr(args, "task_id") and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.task_id):
            raise ValueError(f"--task-id {args.task_id} must be a name, not a path: letters, digits, - and _, "
                             "starting with a letter or digit, at most 80")
        result = dispatch(args)
        sys.stdout.flush()
    except KeyboardInterrupt:
        advice = _left_behind(args, started)
        print(f"\npaper2bench {args.command}: stopped before it finished. {advice}".rstrip(), file=sys.stderr)
        raise SystemExit(130) from None
    except BrokenPipeError:
        # The reader, such as head, has what it wanted. Keep Python from complaining when it closes stdout.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        raise SystemExit(141) from None
    except Exception as error:
        if os.environ.get("PAPER2BENCH_TRACEBACK", "0") not in {"", "0"}:
            import traceback
            print(_hide_keys(traceback.format_exc()), file=sys.stderr, end="")
        advice = _left_behind(args, started)
        print(f"paper2bench {args.command}: {_explain(error, args)}" + (f". {advice}" if advice else ""), file=sys.stderr)
        raise SystemExit(2) from error
    if isinstance(result, int) and result:
        raise SystemExit(result)


if __name__ == "__main__":
    main()

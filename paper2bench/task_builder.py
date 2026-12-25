"""Freeze a scored task from one reviewed description, without writing scoring code.

The builder never runs a submission. It scores the example answers a curator
supplies plus a few that ignore the question, and refuses to write a task whose
rules cannot tell a right answer from a wrong one.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from itertools import islice, product
from pathlib import Path

from .bundles import (MAX_JSON_BYTES, BundleError, _read_regular_file, atomic_bytes, atomic_json, canonical_json, digest,
                      read_artifact, read_json, safe_file, validate_task)
from .declared_metrics import SCORER, ContractError, _length, _lists, output_contract, read_declaration, score_declared

_FIELDS = {"schema_version", "task", "submission", "inputs", "files", "scoring", "examples", "evidence"}
_TASK_FIELDS = {"task_id", "revision", "research_question", "paper_type", "method_kind", "task_mode", "readiness", "source", "limits"}
DEFAULT_LIMITS = {"timeout_seconds": 60, "memory_bytes": 268435456, "cpus": 1, "pids_limit": 64,
                  "workspace_bytes": 16777216, "output_limit_bytes": 16384}
MAX_MIXED, MAX_MIXED_ITEMS = 256, 2_000_000  # Combined constant answers to try, and the values they may hold together.


def _read_yaml(text):
    """Safe YAML, except that a field given twice is refused; YAML would silently keep only the last one."""
    import yaml

    class Loader(yaml.SafeLoader):
        def compose_mapping_node(self, anchor):
            node, seen = super().compose_mapping_node(anchor), set()
            for key, _ in node.value:
                if isinstance(key, yaml.ScalarNode) and key.value != "<<":
                    if key.value in seen:
                        raise yaml.composer.ComposerError(None, None, f"{key.value!r} is given twice", key.start_mark)
                    seen.add(key.value)
            return node

    def refuse_date(loader, node):
        raise yaml.constructor.ConstructorError(None, None, "put dates in quotes", node.start_mark)

    Loader.add_constructor("tag:yaml.org,2002:timestamp", refuse_date)
    return yaml.load(text, Loader=Loader)


def load_description(path):
    """Read a bounded YAML description; JSON is accepted because it is YAML."""
    import yaml
    try:
        data = _read_yaml(_read_regular_file(path, MAX_JSON_BYTES).decode("utf-8"))
        canonical_json(data)  # Refuses dates, sets and other values JSON cannot carry.
    except (yaml.YAMLError, UnicodeDecodeError, TypeError, ValueError, RecursionError) as error:
        raise BundleError(f"Task description is not readable: {str(error)[:300]}") from error
    if not isinstance(data, dict) or set(data) - _FIELDS or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise BundleError(f"A task description needs schema_version 1 and only these fields: {', '.join(sorted(_FIELDS))}")
    if not isinstance(data.get("task"), dict) or set(data["task"]) - _TASK_FIELDS or not isinstance(data["task"].get("source", {}), dict):
        raise BundleError(f"task may only contain: {', '.join(sorted(_TASK_FIELDS))}")
    _refuse_text_numbers(data.get("scoring"))
    _refuse_truth_values(data.get("scoring"))
    return data


def _refuse_text_numbers(value):
    """YAML reads 1e-10 as text, which would surface much later as a confusing error."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key != "choices":
                _refuse_text_numbers(item)
    elif isinstance(value, list):
        for item in value:
            _refuse_text_numbers(item)
    elif isinstance(value, str) and re.fullmatch(r"[-+]?[0-9]+(?:\.[0-9]*)?[eE][-+]?[0-9]+", value):
        raise BundleError(f"YAML reads {value} as text; write it with a decimal point and a signed exponent, such as 1.0e-10")


def _refuse_truth_values(scoring):
    """YAML reads an unquoted yes, no, on or off as true or false, which is neither a number nor a text."""
    if not isinstance(scoring, dict):
        return
    data, outputs = (value if isinstance(value, dict) else {} for value in (scoring.get("data"), scoring.get("outputs")))
    places = {**{f"Reference value {name}": value for name, value in data.items()},
              **{f"Output {name}": rule.get("choices") for name, rule in outputs.items() if isinstance(rule, dict)}}
    for place, value in places.items():
        if any(type(item) is bool for item in (value if isinstance(value, list) else [value])):
            raise BundleError(f"{place}: YAML reads yes, no, on and off as true or false; put them in quotes")


# -- answers that ignore the question --------------------------------------------------

def _trivial_items(rule, good):
    """Values an answer could repeat everywhere without looking at the question."""
    if len(good) == 1:
        good = []  # A single right value is the answer itself; repeating it does not ignore the question.
    if rule["type"] == "text":
        common = Counter(good).most_common(1)
        choices = rule.get("choices", [item for item, _ in common] or [""])
        return {"first choice": choices[0], "last choice": choices[-1], "most common right value": common[0][0] if common else choices[0]}
    low = rule.get("min", min([0, rule.get("max", 0), *good]))
    high = rule.get("max", max([1, low, *good]))
    try:
        average = sum(good) / len(good) if good else 0
    except OverflowError:
        average = 0
    items = {"zero": 0, "one": 1, "lowest": low, "highest": high, "average right value": average,
             "middle right value": sorted(good)[len(good) // 2] if good else 0}
    return {kind: min(max(round(item) if rule.get("whole") else item, low), high) for kind, item in items.items()}


def _constants(declaration, lists, good):
    """For each output, what it looks like when one value is repeated, in the declared shape."""
    constants = {}
    for name, rule in declaration.outputs.items():
        shape = _length(rule, lists)
        values = good[name] if shape else [good[name]]
        constants[name] = {}
        for kind, item in _trivial_items(rule, values).items():
            for size, count in (("", len(values)), (", shortest allowed list", shape[0] if shape else 1)):
                if rule.get("unique"):  # A list without repeats: just count upwards.
                    start = item if rule["type"] == "number" else 0
                    repeated = [start + n for n in range(count)] if rule["type"] == "number" else rule.get("choices", list(map(str, range(count))))[:count]
                else:
                    repeated = [item] * count
                constants[name][kind + size] = repeated if shape else item
    return constants


def _trivial_answers(constants):
    """Whole submissions made of one kind of repeated value."""
    kinds = dict.fromkeys(kind for options in constants.values() for kind in options)
    return {kind: {name: options.get(kind, next(iter(options.values()))) for name, options in constants.items()} for kind in kinds}


def _mixed_answers(declaration, constants, good):
    """A different constant for each output, such as a band from the lowest to the highest value.

    Single choices and single whole numbers stay fixed: trying all of their
    combinations would be guessing the answer, not ignoring the question.
    """
    options = []
    if len(declaration.outputs) < 2:
        return
    for name, rule in declaration.outputs.items():
        listed = isinstance(good[name], list)
        free = len(good[name]) > 1 if listed else rule["type"] == "number" and not rule.get("whole")
        distinct = {}
        for kind, value in constants[name].items():
            if "shortest" not in kind:
                distinct.setdefault(canonical_json(value), (f"{name} is always the {kind}", name, value))
        options.append(list(distinct.values())[:None if free else 1])
    size = sum(len(value) if isinstance(value, list) else 1 for value in good.values())
    for chosen in islice(product(*options), min(MAX_MIXED, MAX_MIXED_ITEMS // max(size, 1))):
        yield ", ".join(text for text, _, _ in chosen), {name: value for _, name, value in chosen}


def _judge(inputs, answer, declaration):
    """pass, fail, "unreadable" for a broken format, or "error" with what stopped the scoring."""
    try:
        result = score_declared(inputs, answer, declaration)
        return result["verdict"], result
    except ContractError as error:
        return "unreadable", str(error)
    except BundleError as error:
        return "error", str(error)


def calibrate(inputs, declaration, good, bad):
    """Show that the frozen rules separate a right answer from wrong and empty ones."""
    verdict, detail = _judge(inputs, good, declaration)
    if verdict != "pass":
        reason = detail if isinstance(detail, str) else ", ".join(item["condition"] for item in detail["checks"] if not item["holds"])
        raise BundleError(f"The known-good answer does not pass: {reason}")
    report = {"known_good": {"value": detail["value"], "sha256": digest(canonical_json(good))}, "known_bad": [], "ignoring_the_question": []}
    for name, answer in bad:
        verdict, detail = _judge(inputs, answer, declaration)
        if verdict == "pass":
            raise BundleError(f"The known-bad answer {name} passes; the rules cannot tell it from a right one")
        if verdict == "error":
            raise BundleError(f"The known-bad answer {name} cannot be scored: {detail}. Add a valid_when condition that fails it")
        report["known_bad"].append({"name": name, "outcome": verdict, "sha256": digest(canonical_json(answer))})
    if not any(item["outcome"] == "fail" for item in report["known_bad"]):
        raise BundleError("Supply a known-bad answer in the right format; a malformed one says nothing about the rules")
    constants = _constants(declaration, _lists(declaration, inputs), good)
    trivial = _trivial_answers(constants)
    tried = set()
    for kind, answer in trivial.items():
        identity = digest(canonical_json(answer))
        if identity in tried:
            continue
        tried.add(identity)
        verdict, detail = _judge(inputs, answer, declaration)
        if verdict == "pass":
            raise BundleError(f"An answer that ignores the question passes: every value is the {kind}")
        if verdict == "error":
            raise BundleError(f"An answer that ignores the question cannot be scored: {detail} (every value is the {kind}). "
                              "Add a valid_when condition that fails it, or it would count as inconclusive instead of wrong")
        report["ignoring_the_question"].append({"every_value": kind, "outcome": verdict})
    # The widest band contains every truth. How loose a rule may be is the curator's call, so this is reported, not refused.
    report["different_constants_that_pass"] = next(
        ([description] for description, answer in _mixed_answers(declaration, constants, good) if _judge(inputs, answer, declaration)[0] == "pass"), [])
    # An output can take part in a condition and still never change the verdict.
    report["outputs_that_never_change_the_verdict"] = [] if len(declaration.outputs) == 1 else sorted(
        name for name in declaration.outputs
        if all(_judge(inputs, {**good, name: answer[name]}, declaration)[0] == "pass" for answer in trivial.values()))
    return report


# -- building ----------------------------------------------------------------------------

def _hidden_in(value, hidden):
    """The name of a hidden list that public data contains, as a list or as one column of its rows."""
    rows = list(value.values()) if isinstance(value, dict) else value
    columns = [rows]
    if rows and any(len(items) == len(rows) for items in hidden.values()):  # Only then can a column be a hidden list.
        if all(isinstance(row, dict) for row in rows):
            columns += [[row.get(key) for row in rows] for key in rows[0]]
        elif all(isinstance(row, list) for row in rows):
            columns += map(list, zip(*rows))
    for name, items in hidden.items():
        if items in columns:
            return name
    return next((found for item in rows if isinstance(item, (dict, list)) and (found := _hidden_in(item, hidden))), None)


def _cell(text):
    """One table cell: the number it spells, otherwise its text."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text.strip()


def _public_data(name, raw, lengths):
    """What an agent could read from a public file: JSON, lines of JSON, YAML or a table as long as a hidden list."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return
    lines = [line for line in text.splitlines() if line.strip()]
    for read in (lambda: json.loads(text), lambda: [json.loads(line) for line in lines]):
        try:
            yield read()
            return
        except (ValueError, RecursionError):
            pass
    if name.lower().endswith((".yaml", ".yml")):
        import yaml
        try:
            yield yaml.safe_load(text)
        except (yaml.YAMLError, ValueError, RecursionError):
            pass
    if {len(lines), len(lines) - 1} & lengths:  # With or without a header line.
        for split in (csv.reader(lines), csv.reader(lines, delimiter=";"), csv.reader(lines, delimiter="\t"), map(str.split, lines)):
            try:
                columns = [list(map(_cell, column)) for column in zip(*split)]
            except csv.Error:
                continue
            yield columns + [column[1:] for column in columns]


def _refuse_exposed(name, raw, answers, hidden, place):
    """Stop when a public file gives away an example answer or a hidden list."""
    for value in _public_data(name, raw, set(map(len, hidden.values()))):
        for example, answer in answers.items():
            if value == answer:
                raise BundleError(f"Example answer {example} is also a public file")
        try:
            leaked = _hidden_in(value, hidden) if isinstance(value, (dict, list)) else None
        except RecursionError as error:
            raise BundleError(f"The public {place} is nested too deeply to look for hidden values") from error
        if leaked:
            raise BundleError(f"The hidden reference list {leaked} is also in the public {place}")


def _located(entries, index):
    """Tie the numbers a scoring rule relies on to exact passages of the paper."""
    from .evidence import locate_quote
    if not isinstance(entries, list) or not 1 <= len(entries) <= 128:
        raise BundleError("evidence must list claims with quotes from the paper")
    visible = [(span["id"], 0, span["end"] - span["start"]) for span in index["spans"]]
    located = []
    for position, entry in enumerate(entries, 1):
        if (not isinstance(entry, dict) or set(entry) != {"claim", "quote"}
                or any(not isinstance(entry[key], str) or not 0 < len(entry[key].strip()) <= 4000 for key in entry)):
            raise BundleError(f"evidence {position} needs a claim and a quote")
        try:
            located.append({"claim": entry["claim"], "citations": locate_quote(index, entry["quote"], visible)[0]})
        except ValueError as error:
            raise BundleError(f"evidence {position} is not in this paper: {error}") from error
    return located


def _named_files(data):
    """The submission, inputs, other public files and example answers a description names."""
    submission, inputs, extra, examples = data.get("submission"), data.get("inputs"), data.get("files", []), data.get("examples")
    if not isinstance(extra, list) or any(not isinstance(name, str) for name in [submission, inputs, *extra]):
        raise BundleError("submission and inputs must name files, and files must list any other public ones")
    if (not isinstance(examples, dict) or set(examples) != {"good", "bad"} or not isinstance(examples["bad"], list) or not examples["bad"]
            or any(not isinstance(name, str) for name in [examples["good"], *examples["bad"]])):
        raise BundleError("examples needs one known-good answer file and a list of known-bad ones")
    return submission, inputs, list(dict.fromkeys([submission, inputs, *extra])), examples["good"], examples["bad"]


def _read_object(root, name):
    try:
        value = read_json(safe_file(root, name))
    except BundleError as error:
        raise BundleError(f"{name}: {error}") from error
    if not isinstance(value, dict):
        raise BundleError(f"{name} must hold one JSON object")
    return value


def build_task(description, output, *, index=None):
    """Check everything, then write the public task and its protected scoring file."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise BundleError("Task destination must not already exist")
    data, root = load_description(description), Path(description).resolve().parent
    submission, input_name, public_names, good, bad = _named_files(data)
    declaration = read_declaration(data.get("scoring"))
    public = {name: read_artifact(root, name) for name in public_names}
    inputs, answers = _read_object(root, input_name), {name: _read_object(root, name) for name in dict.fromkeys([good, *bad])}
    exposed = {digest(raw) for raw in public.values()}
    for name in answers:
        if digest(read_artifact(root, name)) in exposed:
            raise BundleError(f"Example answer {name} is also a public file")
    hidden = {name: value for name, value in (data["scoring"].get("data") or {}).items() if isinstance(value, list) and len(value) > 1}
    for name, raw in public.items():
        _refuse_exposed(name, raw, answers, hidden, "inputs" if name == input_name else f"file {name}")
    evidence = None
    if data.get("evidence") is not None:
        if index is None:
            raise BundleError("evidence quotes can only be checked against the paper; supply it")
        if data["task"].get("source", {}).get("paper_sha256") != index["source"]["sha256"]:
            raise BundleError(f"task source must give the paper_sha256 of the supplied paper, {index['source']['sha256']}")
        evidence = _located(data["evidence"], index)
    calibration = calibrate(inputs, declaration, answers[good], [(name, answers[name]) for name in bad])
    task = {"schema_version": 1, "revision": 1, "readiness": "needs_review", "source": {}, "limits": dict(DEFAULT_LIMITS), **data["task"],
            "files": {name: digest(raw) for name, raw in public.items()}, "entrypoint": submission, "inputs": input_name,
            "predictions": "predictions.json", "required_outputs": output_contract(declaration, inputs)}
    curator = {"schema_version": 1, "task_manifest_sha256": digest(canonical_json(task)), "scorer": SCORER,
               "reference": data["scoring"], "calibration": calibration, **({"evidence": evidence} if evidence else {})}
    packed = canonical_json(curator) + b"\n"
    if len(packed) > MAX_JSON_BYTES:
        raise BundleError("The protected scoring file exceeds 2 MiB; shorten the reference data")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".p2b-task-", dir=output.parent))
    try:
        for name, raw in public.items():
            atomic_bytes(staging / name, raw)
        atomic_json(staging / "task_manifest.json", task)
        atomic_bytes(staging / "curator_manifest.json", packed)
        validate_task(staging / "task_manifest.json", require_executable=task["readiness"] == "ready")
        os.rename(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"task": str(output / "task_manifest.json"), "scoring": str(output / "curator_manifest.json"),
            "readiness": task["readiness"], "calibration": calibration, "scientific_validity": "requires_curator_assessment"}

"""List the runs of one journal: a document that a page can show, and ``paper2bench runs``.

This only reads. Nothing in the runs folder is created, locked or changed. The document can be
passed on: no keys, no home folders, no output of a submission and no model text. Every string
in it goes through ``_text`` or ``_label``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import sqlite3
import sys
import tempfile
import textwrap
import time
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from . import generation
from .journal import JournalError
from .mcp_server import redact

SCHEMA = "paper2bench-runs/v1"
ACTIVE = {"pending", "submission_intent", "running", "cancellation_requested"}
KNOWN = ACTIVE | {"succeeded", "failed", "blocked", "cancelled", "reconciling"}
LABELS = {"wall_seconds": "Wall time (seconds)", "cpu_seconds": "CPU time (seconds)", "requests": "Model requests",
          "input_tokens": "Input tokens", "output_tokens": "Output tokens", "cost_usd": "Cost (US dollars)"}
MAX_EVENTS = 500        # Events shown for one run. A fact says so when there were more.
QUIET_SECONDS = 2 * 60 * 60     # Silence, on top of its own time limit, after which a run no longer looks alive.
HIDDEN, OMITTED = "[redacted]", "[not shown]"


# Reading the record -----------------------------------------------------------------------------

def _copy(source, target):
    """Copy a file and return its digest. A missing or empty file gives None and leaves no copy."""
    seen, size = hashlib.sha256(), 0
    try:
        with open(source, "rb") as reader, open(target, "wb") as writer:
            for block in iter(lambda: reader.read(1 << 20), b""):
                seen.update(block)
                size += writer.write(block)
    except FileNotFoundError:
        pass
    if size:
        return seen.hexdigest()
    Path(target).unlink(missing_ok=True)
    return None


@contextmanager
def open_record(path, *, patience=10.0):
    """A connection to a private copy of the database at ``path``.

    SQLite's own read-only mode does not leave the folder alone: it adds two side files next to a
    record at rest, and rewrites one of them after a crash. So copy the database with its pending
    log until two copies in a row are equal. That is one consistent view, also while another process
    writes and in a folder that cannot be written. Closing a file drops the locks that this process
    holds on it, so do not call this in a process that is executing a run in the same folder.
    """
    path = Path(path)
    if not path.is_file():
        raise JournalError(f"There is no run record in {path.parent}. Check --runs-dir")
    with tempfile.TemporaryDirectory(prefix="paper2bench-runs-") as scratch:
        copy, seen, deadline = Path(scratch) / "runs.sqlite3", None, time.monotonic() + patience
        while True:
            copied = [_copy(f"{path}{side}", f"{copy}{side}") for side in ("", "-wal")]
            if copied == seen:
                break
            if seen is not None and time.monotonic() >= deadline:
                raise JournalError("The run record keeps changing. Try again in a moment")
            seen = copied
        db = sqlite3.connect(copy)
        try:
            db.row_factory = sqlite3.Row
            db.text_factory = lambda raw: raw.decode("utf-8", "replace")
            yield db
        except sqlite3.Error as error:
            raise JournalError(f"{path} is damaged or is not a run record ({error})") from error
        finally:
            db.close()


def _rows(db, table, columns):
    """All rows in the order they were written. An older record may lack a table, or a column (then None)."""
    have = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    if not have:
        return []
    names = ", ".join(column if column in have else f"NULL AS {column}" for column in columns)
    return db.execute(f"SELECT {names} FROM {table} ORDER BY rowid")


def _object(raw):
    """A stored JSON object. Anything else counts as empty."""
    try:
        value = json.loads(raw) if raw else None
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError, RecursionError):
        return {}


def _number(value):
    """A number that JSON and JavaScript can hold, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:       # A whole number beyond the range of a float.
        return None


def _amounts(value):
    return {name: _number(amount) for name, amount in value.items() if _number(amount) is not None}


def _load(db):
    """Every run by ID, in the order they were created, from a few queries over one consistent copy."""
    if not list(db.execute("PRAGMA table_info(runs)")):
        raise JournalError("The file runs.sqlite3 holds no table of runs. Check --runs-dir")
    runs = {}
    for row in _rows(db, "runs", ("id", "state", "created", "updated", "spec")):
        runs[row["id"]] = {"id": row["id"], "state": row["state"], "created": _number(row["created"]), "updated": _number(row["updated"]),
                           "spec": _object(row["spec"]), "attempts": [], "events": [], "limits": {}, "used": {}, "reserved": {}, "children": []}
    for row in _rows(db, "attempts", ("id", "run_id", "state", "created", "updated", "result")):
        if row["run_id"] in runs:
            runs[row["run_id"]]["attempts"].append(dict(row, result=_object(row["result"])))
    for row in _rows(db, "events", ("run_id", "at", "kind", "payload")):
        if row["run_id"] in runs:
            runs[row["run_id"]]["events"].append({"at": _number(row["at"]), "kind": row["kind"], "payload": _object(row["payload"])})
    for row in _rows(db, "budgets", ("run_id", "limits", "used")):
        if row["run_id"] in runs:
            runs[row["run_id"]].update(limits=_amounts(_object(row["limits"])), used=_amounts(_object(row["used"])))
    for row in _rows(db, "reservations", ("run_id", "amounts", "state")):
        if row["run_id"] in runs and row["state"] == "reserved":
            held = runs[row["run_id"]]["reserved"]
            for name, amount in _amounts(_object(row["amounts"])).items():
                held[name] = held.get(name, 0) + amount
    for run in runs.values():
        parent = runs.get(_key(run["spec"].get("parent_run")))
        if parent is not None:
            parent["children"].append(run)
    return runs


def _key(value):
    return value if isinstance(value, str) else None


# Nothing private --------------------------------------------------------------------------------

_KEY_WORDS = re.compile(r"secret|passw|passphrase|credential|authorization|api_?key"
                        r"|(?:^|_)(?:(?:access|private|signing|encryption|ssh|auth|account|client|master)_?key|token|auth|bearer|cookies?"
                        r"|session(?:_id)?|identity_file|known_hosts|user(?:_?name)?|host(?:_?name)?|e_?mail)$")
_OUTPUT_WORDS = re.compile(r"(?:^|_)(?:stdout|stderr|output|text|content|prompt|response|completion|answer|message|traceback|logs?|predictions?)$")
_HOMES = (r"(?:[A-Za-z]:)?[\\/]+(?:home|[Uu]sers)[\\/]+(?:[^\\/\n]{1,64}(?=[\\/])|[^\\/\s'\"]+)", r"(?<![\w.~-])/root(?![\w.-])")
_SECRETS = re.compile(
    r"-----BEGIN[^-]*PRIVATE KEY-----.*"
    r"|(?<![A-Za-z0-9])(?:sk-(?!learn\b)[\w-]{4,}|[spr]k_(?:live|test)_\w{4,}|gh[oprsu]_[A-Za-z0-9]{10,}|github_pat_\w{10,}|glpat-[\w-]{10,}"
    r"|(?:hf|gsk|npm|r8|tgp_v1)_[A-Za-z0-9]{20,}|(?:xai|nvapi|pypi|tvly)-[\w-]{16,}|xox[a-z]-[\w-]{8,}|A[KS]IA[0-9A-Z]{12,}|AIza[\w-]{20,}"
    r"|ya29\.[\w.-]{10,}|eyJ[\w-]{4,}\.[\w-]{4,}(?:\.[\w-]*)?)"
    r"|(?i:\bbearer\s+[\w.~+/=-]{6,})|(?<=://)[^\s/@]+(?=@)|(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.S)
_ASSIGNED = re.compile(r"(?i)((?:(?:api|access|private|account|shared|client|master|signing|encryption|auth|ssh)[_-]?key|secret|token(?!s)|passw|passphrase|credential|authorization|cookie)[\w-]*"
                       r"[\"']?\s*[=:]\s*[\"']?)(?:(?:bearer|basic)\s+)?[^\s\"',;&]+")
# IDs and digests are most of what a record holds, and match no pattern above.
_PLAIN_ID = re.compile(r"(?:sha256:|p2b-)?[0-9a-f]{8,64}(?::execution)?")
# Control characters, marks that reorder or hide text in a terminal or on a page, and letters that show nothing.
_UNSEEN = re.compile("[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff\xad\u034f\u061c\u115f\u1160\u180e\u3164\uffa0\U000e0000-\U000e01ef]+")


@lru_cache(maxsize=8)
def _homes(home):
    own = [re.escape(home) + r"(?![\w.-])"] if len(home) > 1 else []
    return re.compile("|".join([*own, *_HOMES]))


def _tail(path):
    """The last two parts of a path: enough to recognise a task, without the owner's folder names."""
    return "/".join([part for part in re.split(r"[\\/]+", path) if part][-2:])


@lru_cache(maxsize=20000)
def _text(value):
    """One line of text without control characters, secrets, home folders or long paths."""
    if _PLAIN_ID.fullmatch(value):
        return value
    if len(value) > 4000:
        return OMITTED
    text = " ".join(_UNSEEN.sub(" ", value.encode("utf-8", "replace").decode("utf-8")).split())
    text = _homes(os.path.expanduser("~")).sub("~", text)
    text = _ASSIGNED.sub(lambda match: match[1] + HIDDEN, _SECRETS.sub(HIDDEN, text))
    if re.match(r"(?:~|[A-Za-z]:)?[\\/]", text):
        return _tail(text)      # The whole text is one path, which may hold spaces.
    return " ".join(_tail(word) if len(re.findall(r"[\\/]+", word)) > 1 else word for word in text.split(" "))


def _label(value, spaces=False):
    """A name, a code or an ID. A sentence may be output of a submission or of a model, so it is left out."""
    if not isinstance(value, str):
        return None
    text = _text(value)
    return text if len(text) <= 120 and (spaces or " " not in text) else OMITTED


def _path(value):
    """The last two parts of a path. Only a folder or file may have spaces in its name."""
    return _label(value, spaces=bool(re.search(r"[\\/]", value))) if isinstance(value, str) and value else None


def _whole(value):
    """A number to show, as text when JavaScript would round it."""
    number = _number(value)
    return str(number) if isinstance(number, int) and abs(number) >= 2 ** 53 else number


@lru_cache(maxsize=4000)
def _field(key):
    """The name of a field to show, whether it holds something private, and whether it holds output."""
    word = re.sub(r"[^a-z0-9]+", "_", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).lower())
    return _label(key), bool(_KEY_WORDS.search(word)), bool(_OUTPUT_WORDS.search(word))


def _detail(payload):
    """The plain values of an event. ``redact`` knows a few exact key names; the rest is caught here."""
    shown = {}
    for key, value in redact({key: value for key, value in payload.items() if not isinstance(value, (dict, list))}).items():
        name, private, output = _field(key)
        if value is None or isinstance(value, bool):
            shown[name] = value
        elif isinstance(value, str):
            shown[name] = HIDDEN if private else OMITTED if output else _label(value)
        else:
            shown[name] = HIDDEN if private else _whole(value)
    return shown


# What happened, and what to do next -------------------------------------------------------------

RETRY, CHECK, STOP, FRESH = ("Try again", "resume"), ("Check the worker", "reconcile"), ("Stop it", "cancel"), ("Start a new run", "reproduce")
START = ("Start it", "resume")
# Why an execution ended before any job existed. Each of these can be tried again.
_NEVER_RAN = {"preparation_failed": "The run could not be prepared, so nothing was executed.",
              "backend_failed_before_job": "The worker failed before it started a job, so nothing was executed.",
              "interrupted_before_job": "The run was interrupted before it started a job, so nothing was executed.",
              "no_job_started": "No job was started on the worker, so nothing was executed."}
# The short words of the page for each state, so that a run reads the same in a terminal. Finishing is not passing.
_WORDS = {"failed": "failed", "reconciling": "outcome unknown", "cancelled": "stopped by you", "submission_intent": "working", "running": "working",
          "pending": "not started yet", "cancellation_requested": "stopping"}
_NOT_STARTED = {*_NEVER_RAN, "scientific_preparation_failed", "budget_exhausted"}
# Errors after which the saved steps of an authoring run accept a resume: the step ended with a known outcome.
_KNOWN_END = {"ValueError", "BundleError", "ContractError", "EvidenceError", "GroundingError", "ModelBrokerError", "NetworkFetchError",
              "PDFExtractionError", "JSONDecodeError", "UnicodeDecodeError"}


def _outcome(run):
    """Result, report, reason and error of the last attempt, each empty or None when missing or misshapen."""
    result = run["attempts"][-1]["result"] if run["attempts"] else {}
    report = result.get("report_data") if isinstance(result.get("report_data"), dict) else {}
    return result, report, _key(result.get("reason")) or _key(report.get("orchestration_reason")), _key(result.get("error_type"))


def _is_open(run):
    return run["state"] in {"running", "submission_intent", "reconciling", "cancellation_requested"}


def _has_job(run):
    """Whether the last attempt recorded a job on the worker. Without one, reconcile refuses."""
    last = run["attempts"][-1]["id"] if run["attempts"] else None
    return any(event["kind"] in {"job_intent", "job_created"} and event["payload"].get("attempt_id") == last for event in run["events"])


def _can_check(run):
    """Whether reconcile accepts the last attempt: it recorded a job, or it was cut off before a worker that names every job first."""
    return _has_job(run) or (bool(run["attempts"]) and run["attempts"][-1]["state"] in {"submission_intent", "running"}
                             and _inside(run["spec"], "executor_config", "backend") in {"docker", "ssh"})


def _silence(run, now):
    """Hours without a record when that is longer than the run may take, else None."""
    family = [run, *run["children"]]
    times = [value for item in family for value in (item["created"], item["updated"], *(event["at"] for event in item["events"][-1:])) if value is not None]
    limits = run["spec"].get("limits")
    allowed = QUIET_SECONDS + ((_number(limits.get("timeout_seconds")) or 0) if isinstance(limits, dict) else 0)
    return (now - max(times)) / 3600 if now is not None and times and now - max(times) > allowed else None


def _spent(run):
    return any(run["used"].get(name, 0) + run["reserved"].get(name, 0) >= limit
               for name, limit in run["limits"].items() if name in {"wall_seconds", "cpu_seconds"})


def _attempts_left(run):
    allowed = _number(run["spec"].get("max_attempts"))
    return allowed is None or len(run["attempts"]) < allowed


def _advise_execution(run, parent, quiet):
    """One isolated execution, and any kind that this version does not know: resume treats both the same."""
    state, (_, report, reason, _) = run["state"], _outcome(run)
    seed_of_protocol = parent is not None and parent["spec"].get("kind") == "scientific"
    parent_only = [("Show its protocol run", "status")]
    if state == "succeeded":
        if report.get("evaluation_status") == "error":
            return "The code ran, but its output could not be scored. Check the predictions file that it writes, then start a new run.", []
        return None, []
    if state in {"failed", "blocked"}:
        never_ran = state == "failed" and report.get("execution") == "inconclusive"     # No exit code: the worker is at fault, not the submission.
        what = ("The code ran, but an error in Paper2Bench stopped the run before its result was recorded." if reason == "controller_error"
                else "The worker failed, so the code never ran." if never_ran else "The run failed." if state == "failed" else _NEVER_RAN[reason] if reason in _NEVER_RAN
                else "The run used up its budget, so nothing more was executed." if reason == "budget_exhausted" else "The run was blocked before it finished.")
        look = (f" {'The error' if never_ran else 'What it printed'} is in execution_result.json, in the folder of its last attempt."
                if state == "failed" and reason != "controller_error" else "")
        worker = never_ran or reason == "backend_failed_before_job"
        if seed_of_protocol and reason in _NEVER_RAN:       # Nothing was tried, so this seed is still to be done.
            if parent["state"] in ACTIVE:
                return f"{what} Open its protocol run.", parent_only
            if RETRY in _advise_scientific(parent, None)[1]:
                return f"{what} Try its protocol run again.", [("Try its protocol run again", "resume")]
            return f"{what} Its protocol run is over, so correct the cause, then start a new protocol run.", parent_only
        if seed_of_protocol:
            return f"{what} A protocol run never repeats a seed.{look or ' Correct the cause, then start a new protocol run.'}", parent_only
        if reason == "budget_exhausted":
            return f"{what} Start a new run.", [FRESH]
        if not _attempts_left(run) or _spent(run):
            return f"{what}{look} It has no {'attempts' if not _attempts_left(run) else 'time'} left, so start a new run.", [FRESH]
        return what + look + (" Check that the worker is available, then try again." if worker else "" if look else " Try again."), [RETRY]
    again = parent_only if seed_of_protocol else [FRESH]
    if state == "reconciling":
        if _has_job(run):
            return "The outcome is unknown. Check the worker, then reconcile this run.", [CHECK]
        return ("The outcome is unknown, and no job was recorded on the worker, so there is nothing to check there. "
                + ("Open its protocol run." if seed_of_protocol else "Start a new run.")), again
    if quiet is None:
        return None, [STOP] if state != "cancellation_requested" else []
    if state == "pending":
        if seed_of_protocol:
            return "This seed was recorded but never started. Try its protocol run again.", [("Try its protocol run again", "resume")]
        return "The run was recorded but never started, and nothing will start it by itself. Start it, or stop it.", [START, STOP]
    what = _stopping(quiet) if state == "cancellation_requested" else f"Nothing was recorded for {_hours(quiet)}, so the program that ran it has probably ended."
    if _has_job(run):
        return f"{what} Check the worker.", [CHECK]
    if _can_check(run):
        after = "." if state == "cancellation_requested" else ", then open its protocol run." if seed_of_protocol else ", then it can be tried again."
        return f"{what} It recorded no job. Check the worker to close it{after}", [CHECK]
    if state == "cancellation_requested":
        return f"{what} No job was recorded on the worker, so nothing is left to stop.", []
    return f"{what} {'Open its protocol run' if seed_of_protocol else 'Start a new run'}.", again


def _advise_scientific(run, quiet):
    """A protocol run: one child per seed. A seed whose use of time is unknown stops it for good."""
    state, (_, _, reason, _) = run["state"], _outcome(run)
    seeds = [child for child in run["children"] if child["spec"].get("kind") == "execution"]
    if state in {"succeeded", "cancelled"}:
        return None, []
    if state in ACTIVE and quiet is None:
        return None, [STOP] if state != "cancellation_requested" else []
    unknown = [child for child in seeds if _is_open(child)]
    checkable = all(_can_check(child) for child in unknown)
    lost = any(child["reserved"] for child in seeds if not _is_open(child) and child["state"] != "pending")
    if state == "cancellation_requested":
        what = _stopping(quiet)
        if not unknown:
            return f"{what} No seed is running, so nothing is left to stop.", []
        if not checkable:
            return f"{what} A seed has an unknown outcome and recorded no job, so there is nothing to check on the worker.", []
        return f"{what} Check the worker.", [CHECK]
    if state == "pending":
        return "The protocol run was recorded but never started, and nothing will start it now. Stop it, then run paper2bench execute again.", [STOP]
    what = {"scientific_preparation_failed": "The protocol run could not be prepared, so nothing was executed.",
            "aggregate_resource_budget_exhausted": "The protocol run used up its time before every seed had run.",
            "scientific_measurements_violate_protocol": "A measured value breaks an assumption of the protocol, so there is no verdict.",
            "child_preflight_failed_before_submission": "The worker was not ready, so a seed could not start.",
            "scientific_orchestration_interrupted": "The protocol run was interrupted."}.get(reason)
    if state in ACTIVE:
        what = f"Nothing was recorded for {_hours(quiet)}, so the program that ran it has probably ended."
    if reason == "scientific_preparation_failed":
        return f"{what} Check the task and its evaluation file, then run paper2bench execute again.", []
    if unknown:
        before = what + " " if state in ACTIVE else ""
        if not checkable:
            return f"{before}A child run has an unknown outcome and recorded no job, so there is nothing to check on the worker. Start a new run.", [FRESH]
        if not any(_has_job(child) for child in unknown):
            return f"{before}A child run was cut off before it started a job. Check the worker to close it, then this run can be tried again.", [CHECK]
        return f"{before}A child run has an unknown outcome. Check the worker, then start a new run.", [CHECK, FRESH]
    if lost:
        return "A child run ended without a record of the time it used, so this protocol run cannot continue. Start a new run.", [FRESH]
    if reason == "aggregate_resource_budget_exhausted":
        return f"{what} Allow more time in the runtime configuration, then start a new run.", [FRESH]
    if reason == "scientific_measurements_violate_protocol":
        return f"{what} Review the protocol, then run paper2bench execute with the corrected one.", []
    what = what or ("The protocol run failed." if state == "failed" else "The protocol run stopped before it finished.")
    check = " Check that the worker is available, then try again." if reason == "child_preflight_failed_before_submission" else " Try again to run the seeds that are left."
    return what + check, [RETRY]


COUNT = ("Count the call as used", "reconcile --count-as-used")


def _advise_authoring(run, quiet, software):
    """Model calls. Only the Python entry point saves its steps, so only those runs can be resumed."""
    state, (_, _, reason, error) = run["state"], _outcome(run)
    saved = isinstance(run["spec"].get("generation"), dict)
    held = any(run["reserved"].values())
    if state in {"succeeded", "cancelled"}:
        return None, []
    if state in ACTIVE and quiet is None:
        return None, [STOP] if state != "cancellation_requested" else []
    if state == "pending":
        return "The run was recorded but never started, and nothing will start it now. Stop it, then start the command again.", [STOP]
    if state == "cancellation_requested":
        return f"{_stopping(quiet)} Nothing is left to stop.", []
    if state in {"failed", "blocked"} and error == "BudgetExceeded":
        return "The model budget ran out before the work was finished. Allow more in the runtime configuration, then start the command again.", []
    if state in {"failed", "blocked"} and error in {"PolicyDenied", "RuntimeConfigError"}:
        return "The runtime configuration does not allow this work. Correct it, then start the command again.", []
    if (state == "reconciling" or held) and saved and run["spec"]["generation"].get("pipeline_sha256") == software():
        return ("A model call ended without a known result, so it may have been billed. Check the usage page of your provider, "
                "then count the call as used. After that the run can be tried again: finished steps are kept."), [COUNT]
    if state == "reconciling" or held:
        return ("A model call ended without a known result, so what it used is not known and this run cannot continue. "
                "Check the usage page of your provider, then start the command again."), []
    what = f"Nothing was recorded for {_hours(quiet)}, so the program that ran it has probably ended." if state in ACTIVE else "The run stopped before it finished."
    if saved and (state in ACTIVE or reason in {"authoring_checkpoint_recovered", "requests_counted_as_used"} or error in _KNOWN_END):
        if run["spec"]["generation"].get("pipeline_sha256") != software():
            return f"{what} Paper2Bench has changed since then, so it cannot continue. Start the command again.", []
        return f"{what} Try again: finished steps are kept.", [RETRY]
    return f"{what} It cannot continue, so start the command again.", []


def _hours(quiet):
    return f"{quiet:.0f} hours" if quiet < 48 else f"{quiet / 24:.0f} days"


def _stopping(quiet):
    if not quiet:
        return "Stopping it was asked for, but the program that ran it has already ended."
    return f"Stopping it was asked for {_hours(quiet)} ago and is not confirmed, so the program that ran it has probably ended."


def _scorer_changed(spec):
    """Whether the installed scorers are not those that the run recorded. Then resume and reproduce both refuse it."""
    from .evaluation.science import SCIENTIFIC_EVALUATOR_PROTOCOL
    from .methods import SCORER_PROTOCOLS
    if spec.get("kind") == "scientific":
        return (spec.get("scientific_evaluator_protocol") != SCIENTIFIC_EVALUATOR_PROTOCOL
                or spec.get("scorer_protocol") != SCORER_PROTOCOLS.get(_key(spec.get("scorer"))))
    return spec.get("evaluation_bundle") is not None and spec.get("scorer_protocol") not in SCORER_PROTOCOLS.values()


def _advise(run, runs, now, software):
    """One plain sentence or two, and the commands that this state accepts."""
    kind, state = run["spec"].get("kind"), run["state"]
    parent = runs.get(_key(run["spec"].get("parent_run")))
    if state not in KNOWN:
        return "This version does not know the state of this run. Show the run, or update Paper2Bench and look again.", [], parent
    if state == "cancelled":
        return None, [], parent
    quiet = _silence(run, now) if state in ACTIVE else None
    if state == "cancellation_requested" and run["attempts"] and run["attempts"][-1]["state"] not in {"submission_intent", "running"}:
        quiet = 0       # The program gave its last word before the request, so nobody will confirm it.
    sentence, actions = (_advise_authoring(run, quiet, software) if kind == "authoring" else _advise_scientific(run, quiet) if kind == "scientific"
                         else _advise_execution(run, parent, quiet))
    selection = run["spec"].get("executor_config")
    if isinstance(selection, dict) and selection.get("backend") == "injected" and sentence and {RETRY, START, CHECK, FRESH} & set(actions):
        # The command line cannot rebuild a worker that a program supplied, and refuses.
        return f"{sentence} Do that in the Python program that started it, because it supplied its own worker.", [], parent
    if kind != "authoring" and {RETRY, START, FRESH} & set(actions) and _scorer_changed(run["spec"]):
        return (f"{sentence.removesuffix(' Try again.')} The scorer has changed since this run, so use paper2bench execute to run it again.",
                [action for action in actions if action not in (RETRY, START, FRESH)], parent)
    return sentence, actions, parent


def _shell(folder):
    """Quote a folder for a shell. A leading ~ stays outside the quotes, where the shell can read it."""
    if folder == "~" or folder.startswith("~/"):
        return "~/" + (shlex.quote(folder[2:]) if folder[2:] else "")
    return shlex.quote(folder)


def _commands(run, parent, actions, folder):
    found = []
    for label, action in [("Show this run", "status"), *actions]:
        about = parent if label.startswith(("Show its", "Try its")) else run
        found.append({"label": label, "command": f"paper2bench {action} --run {shlex.quote(_label(about['id']) or 'unknown')} --runs-dir {folder}"})
    return found


# The document -----------------------------------------------------------------------------------

def _task(run, runs):
    """The task by its last two path parts. A frozen copy is named after the task that it was copied from."""
    path = None
    for _ in range(20):
        path = run["spec"].get("task") or run["spec"].get("source_task")
        frozen = re.search(r"([^\\/]+)[\\/]frozen[\\/]candidate[\\/]task_manifest\.json$", path) if isinstance(path, str) else None
        origin = runs.get(frozen[1]) if frozen else None
        if origin is None or origin is run:
            break
        run = origin
    plan = run["spec"].get("generation")
    return _path(path) or (_label(plan.get("task_id")) if isinstance(plan, dict) else None)


def _inside(value, *names):
    for name in names:
        value = value.get(name) if isinstance(value, dict) and isinstance(name, str) else None
    return value


def _facts(run, runs):
    spec, (_, report, _, _) = run["spec"], _outcome(run)
    author = _inside(spec, "generation", "runtime", "roles", "author")
    schedule = spec.get("seed_schedule") if isinstance(spec.get("seed_schedule"), list) else []
    seeds = [str(seed) for seed in schedule if _number(seed) is not None]
    found = [("Task", _task(run, runs)), ("Seed", _whole(spec.get("seed"))), ("Evaluation", _label(spec.get("evaluation_profile"))),
             ("Image", _label(spec.get("image"))), ("Attempts allowed", _whole(spec.get("max_attempts"))),
             ("Seeds", ", ".join(seeds[:20]) + (f" and {len(seeds) - 20} more" if len(seeds) > 20 else "") if seeds else None),
             ("Time limit (seconds)", _whole(_inside(spec, "limits", "timeout_seconds"))), ("Worker", _label(_inside(spec, "executor_config", "backend"))),
             ("Paper", _path(_inside(spec, "generation", "pdf"))), ("Paper type", _label(_inside(spec, "generation", "paper_type"))),
             ("Model", _label(_inside(spec, "generation", "runtime", "models", author, "model") or _inside(spec, "generation", "model"))),
             ("Runtime profile", _label(spec.get("profile"))),
             ("Transfer verdict", _label(report.get("transfer_verdict")) if spec.get("evaluation_profile") == "transfer/v1" else None),
             ("Events shown", f"the last {MAX_EVENTS} of {len(run['events'])}" if len(run["events"]) > MAX_EVENTS else None)]
    return [{"label": label, "value": value} for label, value in found if value is not None]


def _budget_label(name):
    """``authoring.requests`` is the limit of one pool: Authoring: model requests."""
    pool, _, dimension = _label(name).rpartition(".")
    label = LABELS.get(dimension, dimension.replace("_", " ").capitalize())
    if pool:
        label = f"{pool.replace('_', ' ').capitalize()}: {label if label[1:2].isupper() else label[:1].lower() + label[1:]}"
    return label


def _evaluation(run):
    result, report, _, _ = _outcome(run)
    if not isinstance(result.get("report_data"), dict):
        return None
    metric = report.get("metric") if isinstance(report.get("metric"), dict) else {}
    # The installed scorers keep the name of their value apart from it. That value is the score, so it comes first and by its name.
    score = _label(metric.get("metric")) if _number(metric.get("value")) is not None else None
    metrics = [{"name": score, "value": metric["value"]}] if score else []
    metrics += [{"name": _label(name), "value": value} for name, value in sorted(metric.items()) if _number(value) is not None and not (score and name == "value")]
    for item in report.get("criteria") if isinstance(report.get("criteria"), list) else []:
        summary = item.get("summary") if isinstance(item, dict) else None
        if isinstance(summary, dict) and _number(summary.get("mean")) is not None:
            metrics.append({"name": f"{_label(item.get('metric_id')) or 'metric'} (mean of {_whole(summary.get('n_runs')) or 'all'} runs)", "value": summary["mean"]})
    seeds = report.get("seeds") if isinstance(report.get("seeds"), list) else []
    return {"profile": _label(report.get("evaluation_protocol") or report.get("evaluation_profile")), "pass": report.get("pass") is True,
            "execution": _label(report.get("execution")) or "not_run", "method_output": _label(report.get("method_output")) or "not_run",
            "scientific_reproduction": _label(report.get("scientific_reproduction")) or "not_assessed",
            "evaluation_status": _label(report.get("evaluation_status")), "metrics": metrics,
            "seeds": [{"seed": _whole(item.get("seed")), "status": _label(item.get("status")), "run": _label(item.get("child_run_id"))}
                      for item in seeds if isinstance(item, dict)]}


def _attempt(item, run):
    _, _, reason, error = _outcome({"attempts": [item]})
    created = _number(item["created"])
    created = run["created"] if created is None else created
    updated = _number(item["updated"])
    return {"id": _label(item["id"]), "state": _label(item["state"]) or "unknown", "created": created, "updated": created if updated is None else updated,
            "reason": _label(reason), "error_type": _label(error)}


def _seconds(generated_at):
    try:
        moment = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
        return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).timestamp()
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def build_runs(journal, *, generated_at, name) -> dict:
    """The runs document of one journal, newest run first.

    ``journal`` is a RunJournal, or the path of its database. ``name`` is the runs folder as the
    commands in the document should name it. The document calls the journal by its last part.
    """
    with open_record(getattr(journal, "path", journal)) as db:
        records = _load(db)
    now, folder, runs, by_state = _seconds(generated_at), _shell(name), [], {}
    software = lru_cache(maxsize=1)(lambda: generation.pipeline_identity())      # Hashes the package, so at most once.
    for run in records.values():
        times = [value for value in (run["created"], run["updated"], *(event["at"] for event in run["events"][:1])) if value is not None]
        run["created"] = times[0] if times else 0
        run["updated"] = run["created"] if run["updated"] is None else run["updated"]
    for run in records.values():
        state = _label(run["state"]) or "unknown"
        attention, actions, parent = _advise(run, records, now, software)
        by_state[state] = by_state.get(state, 0) + 1
        runs.append({
            "id": _label(run["id"]) or "unknown", "kind": _label(run["spec"].get("kind")) or "unknown", "state": state, "active": state in ACTIVE,
            "created": run["created"], "updated": run["updated"], "parent": _label(run["spec"].get("parent_run")),
            "children": [_label(child["id"]) for child in run["children"]], "attention": attention,
            "commands": _commands(run, parent, actions, folder), "facts": _facts(run, records),
            "budget": [{"name": _label(key), "label": _budget_label(key), "limit": limit, "used": run["used"].get(key, 0), "reserved": run["reserved"].get(key, 0)}
                       for key, limit in sorted(run["limits"].items())],
            "attempts": [_attempt(item, run) for item in run["attempts"]], "evaluation": _evaluation(run),
            "events": [{"at": run["created"] if event["at"] is None else event["at"], "kind": _label(event["kind"]) or "unknown", "detail": _detail(event["payload"])}
                       for event in run["events"][-MAX_EVENTS:]]})
    runs.sort(key=lambda run: (-run["created"], run["id"]))
    return {"schema_version": 1, "kind": SCHEMA, "generated_at": generated_at, "journal": _folder_name(name),
            "totals": {"runs": len(runs), "active": sum(run["active"] for run in runs), "attention": sum(run["attention"] is not None for run in runs),
                       "by_state": dict(sorted(by_state.items()))}, "runs": runs}


# The command ------------------------------------------------------------------------------------

def _folder_name(name):
    last = re.split(r"[\\/]", name.rstrip("\\/"))[-1]
    return _text(last) if last not in {"", ".", "..", "~"} else "runs"


def _shared_folder(typed):
    """The runs folder for a document that may be passed on: at most two parts, with ~ for the home folder."""
    path = Path(typed).expanduser()
    home = Path(os.path.expanduser("~"))
    if path.is_absolute() and home in path.parents:
        parts, start = path.relative_to(home).parts, "~/"
    else:
        parts, start = [part for part in path.parts if part != path.anchor], path.anchor
    if len(parts) > 2 or re.match(r"/+(?:home|Users)/", str(path)) and start != "~/":
        return path.name or "runs"
    return start + ("/".join(parts) or ("" if start else "."))


def _width(text):
    return sum(0 if unicodedata.combining(character) else 2 if unicodedata.east_asian_width(character) in "WF" else 1 for character in text)


def _fit(text, room):
    """Cut text to a number of terminal columns, and fill it up to them."""
    if _width(text) > room:
        while text and _width(text) > room - 3:
            text = text[:-1]
        text += "..."[:room]
    return text + " " * (room - _width(text))


def _age(seconds):
    if seconds < 60:
        return "now"
    for size, unit, length in ((3600, "m", 60), (48 * 3600, "h", 3600), (1000 * 86400, "d", 86400)):
        if seconds < size:
            return f"{seconds // length:.0f}{unit}"
    return f"{seconds // (365 * 86400):.0f}y"


def _word(run):
    """What the page calls the state of a run."""
    if run["state"] == "succeeded":
        return "not scored" if not run["evaluation"] else "passed" if run["evaluation"]["pass"] else "did not pass"
    if run["state"] == "blocked":
        return "could not start" if not run["attempts"] or run["attempts"][-1]["reason"] in _NOT_STARTED else "blocked"
    return _WORDS.get(run["state"], run["state"])


def _what(run):
    """A short name for one run and, apart from it, what tells it from its neighbours."""
    facts = {fact["label"]: str(fact["value"]) for fact in run["facts"]}
    if "Task" not in facts:
        return ", ".join([run["kind"], *([facts["Runtime profile"]] if "Runtime profile" in facts else [])]), ""
    name = facts["Task"][:-len("/task_manifest.json")] if facts["Task"].endswith("/task_manifest.json") else facts["Task"]
    if run["evaluation"] and run["evaluation"]["seeds"]:
        return name, f", {len(run['evaluation']['seeds'])} seeds"
    return name, f", seed {facts['Seed']}" if "Seed" in facts else ""


def _table(document, *, shown, width, colour):
    """Lines for a terminal: the newest runs, then those that need a person with the command to run."""
    totals, runs, now = document["totals"], document["runs"], _seconds(document["generated_at"]) or 0
    lines = [f"{totals['runs']} {'run' if totals['runs'] == 1 else 'runs'} in {document['journal']}: {totals['active']} active, {totals['attention']} "
             f"{'needs' if totals['attention'] == 1 else 'need'} attention"]
    if not runs:
        return lines
    states = min(22, max(5, *(len(_word(run)) for run in runs[:shown])))
    room = width - 32 - 2 - 4 - 2 - states - 2
    lines += ["", f"{'RUN ID':32}   AGE  {'STATE':{states}}  WHAT"]
    paint = {"failed": 31, "blocked": 31, "could not start": 31, "outcome unknown": 33, "did not pass": 33, "passed": 32, "not scored": 2, "stopped by you": 2}
    for run in runs[:shown]:
        name, more = _what(run)
        state = _fit(_word(run), states)
        if colour:
            state = f"\x1b[{paint.get(_word(run), 36)}m{state}\x1b[0m"
        lines.append(f"{_fit(run['id'], 32)}  {_age(now - run['created']):>4}  {state}  {_fit(name, max(3, room - _width(more))).rstrip()}{more}")
    if len(runs) > shown:
        lines.append(f"The newest {shown} of {len(runs)}. Use --limit {min(len(runs), shown * 5)} to see more.")
    waiting = [run for run in runs if run["attention"]]
    if waiting:
        lines += ["", "Needs attention"]
    for run in waiting[:min(shown, 10)]:
        # The first command only shows the run. The next one, if there is one, gets it moving.
        following = run["commands"][min(1, len(run["commands"]) - 1)]
        lines += ["", f"{run['id']}  {_word(run)}", *textwrap.wrap(run["attention"], width, initial_indent="  ", subsequent_indent="  "),
                  f"  {following['label']}:", f"  {following['command']}"]
    left = len(waiting) - min(shown, 10)
    if left > 0:
        lines += ["", f"{left} more {'needs' if left == 1 else 'need'} attention. Use --html FILE to see all of them on one page."]
    return lines


def _say(text, stream=None):
    """Print text that a narrow character set cannot hold with question marks, never with a traceback."""
    stream = stream or sys.stdout
    encoding = getattr(stream, "encoding", None) or "utf-8"
    print(text.encode(encoding, "replace").decode(encoding, "replace"), file=stream)


def _write_page(document, target, runs_dir):
    from .bundles import atomic_bytes
    from .page import PageError, render_page
    if not target:
        raise ValueError("--html is empty. Name a file for the page")
    place, record = Path(target).expanduser().resolve(), Path(runs_dir).expanduser().resolve()
    if place.is_dir():
        raise ValueError(f"{target} is a folder. Name a file for the page")
    if place.exists() and not place.is_file():      # Writing replaces what is there, which must not be a device.
        raise ValueError(f"{target} is not a regular file. Choose another name for the page")
    if place == record or record in place.parents:
        raise ValueError("Choose a place for the page outside the runs folder. This command never writes there")
    try:
        page = render_page("runs.html", document, title=f"Runs in {document['journal']}")
    except PageError as error:
        raise ValueError(f"{error}. Use --limit to leave out older runs") from error
    atomic_bytes(Path(target).expanduser(), page.encode("utf-8"))      # A link is replaced. What it points to stays as it is.


def runs_command(args) -> int:
    """List runs in the terminal, as JSON or as a page. Returns 2 with one line when that is not possible."""
    try:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        # Commands in the terminal name the folder as it was typed. A document that may be passed on does not.
        paged = args.html is not None
        name = _shared_folder(args.runs_dir) if args.json or paged else args.runs_dir
        document = build_runs(Path(args.runs_dir).expanduser() / "runs.sqlite3", generated_at=now, name=name)
        states = document["totals"]["by_state"]
        if args.state:
            document["runs"] = [run for run in document["runs"] if args.state.lower() in {run["state"], _word(run)}]     # Either name.
        if args.json or paged:
            # Totals keep describing the whole record, so a reader can see that runs were left out.
            document["runs"] = document["runs"][:args.limit]
        if paged:
            _write_page(document, args.html, args.runs_dir)
            count, total = len(document["runs"]), document["totals"]["runs"]
            _say(f"Wrote {args.html} with {'all ' if count == total else f'{count} of '}{total} runs. It is a snapshot: run this again for a new one.",
                 sys.stderr if args.json else None)
        if args.json:
            _say(json.dumps(document, indent=2, allow_nan=False, ensure_ascii=(sys.stdout.encoding or "").lower().replace("-", "") != "utf8"))
        elif not paged:
            terminal = sys.stdout.isatty()
            width = max(60, min(120, shutil.get_terminal_size((80, 24)).columns)) if terminal else 80
            lines = _table(document, shown=args.limit or 20, width=width,
                           colour=terminal and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb")
            if not states:
                lines.append("Start one with: paper2bench execute --task FOLDER")
            elif args.state and not document["runs"]:
                lines.append(f"No run is in the state {_text(args.state)}. States here: {', '.join(states)}.")
            _say("\n".join(lines))
        sys.stdout.flush()
    except BrokenPipeError:     # The reader, such as head, has seen enough.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (ValueError, OSError) as error:
        _say(f"paper2bench runs: {' '.join(str(error).split())}", sys.stderr)
        return 2
    return 0


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def add_runs_parser(subparsers):
    """Add ``paper2bench runs`` to the commands of the real parser."""
    parser = subparsers.add_parser("runs", help="List local runs, with what needs attention and what to do next")
    parser.add_argument("--runs-dir", default="./runs", help="Folder with the run record (default: ./runs). Nothing in it is changed")
    parser.add_argument("--html", metavar="FILE", default=None, help="Write one page that works offline, outside the runs folder")
    parser.add_argument("--json", action="store_true", help="Print only the document that the page shows")
    parser.add_argument("--state", default=None, help="Only runs in this state, such as failed or running")
    parser.add_argument("--limit", type=_positive, default=None, help="At most this many runs, newest first (terminal default: 20)")
    parser.set_defaults(func=runs_command)
    return parser

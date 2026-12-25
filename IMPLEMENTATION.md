# Paper2Bench 0.4.0a2 implementation

This workspace extends upstream commit `55a3ca5eeb389c994962a375848bb5e9ca455ad9`.
The original MIT license and generation interfaces remain. The extension adds
bounded model runtimes, source evidence, durable authoring checkpoints, isolated
local/SSH workers, and reviewed scientific protocol execution from the
[implementation brief](paper2bench-implementation-brief.md). These changes are in
this checkout; installing an upstream release does not install this extension.

## Install and run without a model

Python 3.10 or newer is declared; verification used Python 3.11 on macOS and Linux
containers. Install from this checkout and stage the execution image explicitly:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
docker pull python:3.11-slim
.venv/bin/python -m paper2bench doctor --execution
.venv/bin/python -m paper2bench validate --task examples/tasks/linear-fit/task_manifest.json --executable
.venv/bin/python -m paper2bench execute \
  --task examples/tasks/linear-fit/task_manifest.json \
  --evaluation-bundle examples/tasks/linear-fit/curator_manifest.json \
  --evaluation-profile method_output/v1
```

Replace `linear-fit` with `knapsack` for the symbolic optimization example. Both
run without a foundation model or API key. Linear fitting emits predictions
scored against protected labels; knapsack uses a dynamic programming submission
checked by a separate exhaustive oracle. They are synthetic computational
demonstrations, not published-paper reproductions.

Docker must already be running. Execution never pulls an image automatically;
the controller resolves and records its immutable image ID. Candidate code runs
inside the selected worker container.

## Local and hosted model runtimes

`paper2bench.llm.chat` routes through bounded nonstreaming text adapters for
OpenAI, Anthropic, Ollama, and explicit OpenAI-compatible endpoints. Start with
[runtime.local.yaml](examples/runtime.local.yaml) or
[runtime.cloud.yaml](examples/runtime.cloud.yaml). Select installed/available
model IDs and endpoints before using a profile.

```bash
export P2B_LOCAL_MODEL=your-installed-ollama-model
.venv/bin/python -m paper2bench doctor --runtime-config examples/runtime.local.yaml
.venv/bin/python -m paper2bench run --pdf paper.pdf --task-id study_a \
  --research-question 'Does the stated method improve the primary metric?' \
  --runtime-config examples/runtime.local.yaml --output-dir output
```

Author, reference, candidate-agent, and judge roles have explicit bindings and
budget pools. A profile takes precedence over historical model defaults; select
all role models in the profile instead of legacy model flags. Cloud credentials
are environment-variable references, never values embedded in YAML or candidate
bundles. Export them explicitly or load them in trusted caller code; there is no
automatic `.env` loading. Calls without a runtime profile retain the legacy
unbudgeted model path.

The local profile is **operator-trusted local routing**. It denies cloud
providers, known cloud aliases, nonlocal endpoints, external dataset lookups, and
cloud fallback. A loopback model server can itself forward requests, so this is
not an independently enforced offline boundary. `verified_offline_required: true`
fails closed without a trusted egress-attestation callback supplied through the
Python API. `--offline` requires a local-only profile and does not create that
attestation. The network-disabled candidate worker is a separate boundary from
the controller's model server.

Only nonstreaming text inference is implemented. Native tool calling, vision,
provider-enforced structured output, streaming, training, and automatic model
fallback are unsupported. Conservative context preflight rejects oversized
prompts instead of silently truncating them.

## Explicit live runtime probes

Ordinary `doctor` validates configuration and makes zero model calls. `--probe`
explicitly sends a bounded public arithmetic fixture through the selected role:

```bash
.venv/bin/python -m paper2bench doctor \
  --runtime-config examples/runtime.certify-local.yaml --probe --role author \
  --max-probe-tokens 32 --probe-output runs/certification/local-probe.json
```

The supplied profile targets an already installed `llama3.2:latest` on local
Ollama; it does not download a model. Hosted probes additionally require explicit
`--allow-cloud` and provider-specific credential references. They consume the
normal durable role budget and have no automatic retries or fallback.

Reports distinguish `passed`, `failed`, and `blocked`, record dispatch intent,
usage and timing, and check exact JSON-text arithmetic. Ollama inventory/model
digests are checked before and after the call. This is server-reported identity,
not independent weight measurement or egress attestation. Passing the fixture
establishes that bounded text interaction worked; it does not certify general
model quality, native JSON schemas, tools, or vision.

## Source evidence and bounded context

The evidence tools index source/page/span hashes and exact text offsets, select
context under an explicit UTF-8 byte budget, and extract citation-grounded
requirements in checkpointed chunks:

```bash
.venv/bin/python -m paper2bench index --pdf paper.pdf -o paper.index.json
.venv/bin/python -m paper2bench select-context --index paper.index.json \
  --query 'method, primary metric, data split and compute budget' \
  --budget-bytes 24000 -o paper.context.json
.venv/bin/python -m paper2bench evidence-extract --index paper.index.json \
  --checkpoint evidence.checkpoint.json --runtime-config examples/runtime.local.yaml \
  -o paper.requirements.json
```

Selections expose omitted/partial spans, coverage, missing sections, and review
needs. The model supplies quotes and never offsets: the controller finds each quote
in the excerpts it sent, tolerating line breaks and split words, and stores the exact
source characters. A quote that is absent, or that stops inside a number, is refused.
One bad requirement no longer discards its whole chunk. Requirements
distinguish stated, inferred, assumed, unresolved, and conflicting information;
model prose cannot create source evidence. Checkpoints bind source, index,
prompt/schema, and model identity. An interrupted unknown dispatch is not
automatically replayed. Section/equation/table/figure references are heuristic;
PDF layout, visual content, and extraction loss still require review. Indexing
alone does not establish a complete experimental method.

### Grounded drafting

`run --ground` uses these tools inside the generation workflow. Without the flag,
generation is unchanged.

| Step | Who does it | Saved in `tasks/<id>/grounding/` |
|---|---|---|
| Extract requirements with quotes | author model, quotes located by the controller | `evidence_index.json`, `requirements.json` |
| Draft the configuration and plan | author model, given the requirements without results | `original/` |
| Audit the draft | controller only | `original/report.json` |
| Propose line edits for errors and `repairable` warnings | author model, up to `--max-repairs` rounds | `repairs.json`, including every refusal |
| Accept or refuse each edit, then audit again | controller only | `report.json`, `report.md`, `review.html`, `plan_with_citations.md` |

The audit compares values, units, names, model and dataset identifiers, table and
figure references, limits, negations, metrics and critical requirements with the
source, and checks that no result reaches text the candidate can read. The same
quantity in another exact unit (45 minutes, 0.75 h) counts as stated. An edit is
kept only if errors and `repairable` warnings together
decrease and no new one appears. It cannot change the
research question, constraints or other protected fields. Text in a paper can
influence what a model extracts, but it cannot change what the audit does with a
given requirement list.

A kind of finding raises an error only if it was right at least nine times out of ten on
unseen papers, and on at least three of them (`TRACK_RECORD` in `paper2bench/grounding.py`,
counted from six recorded rounds). Any other kind raises a warning: it has been wrong too
often, or has come up too rarely, to block, so a person compares the draft with the paper
and decides. A report is `findings` (at least one error), `inconclusive`
(partial extraction or no critical requirement), `warnings` (only warnings) or `clean`
(neither). The task is `blocked` while errors remain and `needs_review` otherwise.
`stopped_because` says why repairs ended, for example
`budget_exhausted`; the finished draft is kept in every case. Extraction needs
about one model call per 12 KB of paper text. A paper that cannot fit the request
budget is refused before the first call.

`check-draft` repeats the audit on a task directory without calling a model, and
exits 0 only for a clean report, so a draft with warnings exits 1. Pass
`--requirements` to `run` or `check-draft` to
use a corrected list.

Limits: the audit reads words and numbers, not meaning. The best estimate comes from rounds
6 and 7, nine synthetic papers written without access to the checker: it flagged 35 of 57
factual mistakes and 27 of 69 changes of wording, and wrongly blocked 9 of 27 correct plans.
Most of what caused those blocks is corrected, but the present version has not been tried on
new papers. Earlier rounds looked better (191 of 253 flagged) because their papers were written
together with the checker ([measurements](examples/draft-checker/README.md)). It cannot
report a requirement that extraction missed, although it lists passages with settings that no
requirement cites. A clean report is not a scientific review.

Downloads use bounded public-only HTTP(S), validate redirects and DNS answers,
connect to the validated address with TLS hostname verification, and ignore
environment proxies. Local-only policy covers downloads and dataset validators;
offline resource checks report `not_run`.

PDF parsing uses a stripped-environment child with input/page/text, CPU, stdout,
and wall-time limits. It is not a VM boundary for native parser vulnerabilities.
Hard parser RAM enforcement is unsupported on macOS and reported by
`parser_limits_profile()`; requiring it fails before parsing. Use a dedicated
Linux/VM parser when that assurance is necessary.

## Isolated local, remote, and GPU execution

Workers run candidate code as an unprivileged identity in a network-disabled
Linux container with a read-only root, dropped capabilities, PID/memory/CPU
limits, bounded tmpfs/output, and a deadline. Validated regular-file snapshots
move through bounded streams. No host directory, Docker socket, controller
credential, curator label, or hidden scorer is mounted into the candidate.
Timeout/cancellation reports whether cleanup was confirmed. This is a trusted
single-user Docker/VM profile, not a hostile multitenant isolation claim.

The operator can select a local Docker backend or `SSHExecutor` through runtime
configuration/Python. SSH uses an explicit identity and pinned known-hosts file,
disables forwarding/config/proxy inheritance, and invokes the fixed installed
worker module. The controller persists job intent before acknowledging remote
container creation. Lost transport preserves exact job identity for
reconciliation instead of silently repeating the experiment. Local-only policy
denies remote SSH dispatch. See [worker setup](examples/workers/README.md).

The GPU profile selects explicit stable NVIDIA UUIDs on a dedicated Linux worker,
checks the NVIDIA runtime, capacity and optional idleness, and uses per-user
advisory leases. It has no CPU fallback and no hard VRAM quota. Dedicated-device
ownership remains an operator assertion, and framework/image/driver compatibility
needs a real worker check. External SSH servers and NVIDIA hardware have not been
exercised in this workspace; the transport has been tested with a real local
worker subprocess and Docker container.

`--seed` / `ExecutionRequest(seed=...)` seeds Python `random` and exposes
`PAPER2BENCH_SEED` inside each fresh worker. It does not automatically seed
NumPy/PyTorch/JAX or remove accelerator nondeterminism.

## Candidate access to target models

An opt-in file broker lets the verification agent's isolated code request text
experiments against operator-selected model bindings. Start with
[runtime.broker-local.yaml](examples/runtime.broker-local.yaml):

```bash
export P2B_LOCAL_MODEL=your-installed-ollama-model
.venv/bin/python -m paper2bench doctor --runtime-config examples/runtime.broker-local.yaml
.venv/bin/python -m paper2bench verify --instruction-gt instruction_gt.txt --pdf paper.pdf \
  --runtime-config examples/runtime.broker-local.yaml
```

The candidate writes `model_requests.json` using fixed public target IDs. After a
successful code block, the controller validates the batch, calls only those
configured bindings, and places `model_responses.json` into the next snapshot.
The worker keeps `network: none` and receives no provider keys or HTTP endpoint.
This integration applies to `verify` / `run --verify`; the public `ModelBroker`
SDK also supports trusted controller integrations.

Operator ceilings bound requests, each batch, token reservations, and total
output. Calls share the durable experiments budget and remaining agent deadline.
Private receipts freeze request content and runtime identity before dispatch.
Known results are replayed from receipts without another call; changed content
under an existing request ID is rejected, and unknown outcomes are not
automatically resubmitted. Only text generation is admitted; tasks cannot supply
arbitrary providers, URLs, credentials, or tools. The local-server trust caveat
above still applies.

## Evaluation and reviewed scientific protocols

Public task manifests pin files by SHA-256. Candidate exports exclude curator
files and unknown fields; YAML uses an allowlist. Hidden labels and installed
scorers stay in the controller. Scoring consumes bounded data-only JSON,
recomputes metrics, and ignores printed gold scores. Hashes establish identity
and integrity, not scientific truth.

Bundle reads bind regular files and directory components to open descriptors,
enforce limits on actual bytes read, and reject symlink substitution. Public YAML
projection also limits expanded nodes and text, including compact alias graphs.
Source downloads reject contradictory HTTP framing and incomplete bodies.

`execution/v1` checks isolated job completion; `method_output/v1` uses an installed
scorer or a declared scoring file. Legacy `verify` uses strict
version-2 claim-F1 or rubric scoring and reports conclusion similarity separately.
Malformed/truncated responses, string booleans, empty claims, and invalid scores
are rejected. `execution_verified` means a successful code block was observed;
legacy verification does not establish full method fidelity or scientific
reproduction. New model-generated tasks remain `needs_review`, and
`instruction_gt.txt` is a reference draft.

Scored runs pin the installed scorer revision; scientific parents also pin the
scientific evaluator revision. Resume and linked re-execution reject changed or
missing revision pins. Coded scorers retain exact integer and binary-float values, and the
scientific evaluator reads numbers as written, so rounding cannot turn a failed discrete objective or a
zero-tolerance comparison into a pass. Interval equivalence validates the interval
and its declared construction before using it as evidence.

### Declared scoring

`declared_metrics/v1` scores a submission from data in the protected curator file, so a
new paper needs no new scoring code. The file declares outputs, hidden reference data,
named formulas, `valid_when` conditions, `pass_when` conditions and the reported metric.

- Formulas are parsed and interpreted over a closed set of operations. Nothing in the
  file is imported, looked up by name or executed.
- Numbers mean what is written, and values are kept as whole numbers over a common
  denominator. Sums, products, means, medians, ranks and comparisons are exact. Dividing
  by a list, `sqrt`, `log` and `exp` round to 34 significant digits.
- A failed `valid_when` condition makes the observation invalid: the submission fails and
  a scientific run records missing evidence instead of a value.
- Work and size limits are counted, never timed, so a verdict does not depend on the
  machine. An output that breaks its declared format cannot be scored.
- Reports name conditions by position and leave out quantities computed only from hidden
  data.

Written as data, the rules of the three coded scorers gave the same verdict on 4,000
linear, 1,500 knapsack and 150 Adam submissions, most of them altered at random. The
recorded Adam trajectories score 0.6150479326113306 either way.

`build-task` freezes a task from one description after checking that it can tell right
from wrong (see the [README](README.md#scoring-a-new-paper-without-writing-code)). It
never runs the submission. `readiness: ready` has to be written by the curator, and the
scientific profiles below still need their own reviewed protocol.

For an explicitly reviewed contract, `reproduction/v1` and `transfer/v1` freeze
the exact source, task, code, data, seed schedule, stopping rule, metric criteria,
dependencies, and curator method-review evidence before dispatch. The controller
executes each prescribed seed in a fresh worker and builds protected measurement
evidence through installed scorers. Missing/failed seeds remain visible; it does
not rerun scientific failures to seek a favorable result. Fidelity, execution,
empirical agreement, and transfer remain distinct: faithful contradictory
results can pass fidelity/execution and fail agreement.

Run the synthetic contract fixture to exercise this orchestration:

```bash
.venv/bin/python examples/protocols/build_contract_fixture.py output/science-fixture
.venv/bin/python -m paper2bench validate-protocol \
  --task output/science-fixture/task_manifest.json \
  --protocol output/science-fixture/curator_manifest.json
.venv/bin/python -m paper2bench execute --task output/science-fixture/task_manifest.json \
  --evaluation-bundle output/science-fixture/curator_manifest.json \
  --evaluation-profile reproduction/v1
```

Use a new destination for the builder. Its source text and author review are
explicit synthetic test evidence, not an independent review or a published-paper
reproduction. Real research needs a curator-supplied source, implementation
review, protocol, and an installed scorer or declared scoring file. No general training/simulation
plugin or arbitrary-paper scientific guarantee is implemented.

Metric rules include absolute/relative agreement and prespecified interval
equivalence. Hoeffding intervals require declared bounded outcomes and an
independence assumption, with Bonferroni correction for multiple metrics;
inconclusive intervals do not establish equivalence. `calibrate` compares recorded
judge decisions with provenance-linked expert labels while preserving
abstentions and sample size. Meeting supplied sample-level targets does not
certify general judge performance. See [protocol details](examples/protocols/README.md).

## Checkpoints, state, and recovery

Runs use a transactional SQLite journal and private artifact directories.
Submission intent, model budget reservations, and job names commit before
external dispatch. Failed attempts and unknown usage remain visible across
restarts. Reports commit before terminal success, allowing recovery without
re-executing completed work.

```bash
.venv/bin/python -m paper2bench status --run RUN_ID
.venv/bin/python -m paper2bench resume --run RUN_ID
.venv/bin/python -m paper2bench reproduce --run RUN_ID
.venv/bin/python -m paper2bench cancel --run RUN_ID
.venv/bin/python -m paper2bench reconcile --run RUN_ID
.venv/bin/python -m paper2bench reconcile --run RUN_ID --terminate
.venv/bin/python -m paper2bench reconcile --run RUN_ID --count-as-used
```

Normal non-`--split-rqs` `run` with a runtime profile checkpoints parse,
classification, extraction, rendering, planning, and optional verification.
It freezes a private source snapshot and binds software/prompts/template/runtime
identity. `resume` reuses completed historical artifacts and retries only known
failed stages within the original remaining budgets and attempt limits. Unknown
outcomes block automatic replay; changed identities are rejected. Task-output
locking prevents concurrent authors from mixing artifacts. This is historical
artifact reuse, not a fresh model replication.

Custom template bytes and optional verification data are frozen before authoring.
Edits during generation cannot change those inputs under the original identity;
resume rejects changed source inputs or historical snapshot artifacts. The task
lock covers journal creation through finalization. After a controller crash,
resume can recover fully settled stages and completed receipts without replaying
model calls. Running/unknown stages or reserved usage still require reconciliation.

A request that the provider refused or never answered, such as an HTTP 429, stays
reserved because it may have been billed, and the run waits as `reconciling`.
`reconcile --run RUN_ID` lists these requests with their reserved amounts and the
state of each stage, and changes nothing. After checking the provider's usage page,
a person can add `--count-as-used`. The requests then count as used at their full
reserved amount, or at the measured amount where that is higher. The decision is
recorded, the attempt ends as failed, and `resume` continues: finished stages are
kept, and a stage without a known outcome runs, and may be billed, again. The flag is
refused while the program of the run may still be working, does nothing the second
time, and does not apply to execution or protocol runs. A run that saved no stages can
be settled this way but not resumed.

Cancellation that wins finalization raises an error instead of returning authoring
success. Checkpoint limits apply to the exact serialized bytes written.

`--split-rqs` retains the legacy orchestration and has no multistage checkpoint
resume. Standalone stage commands have durable model budgets when a profile is
used, but no automatic generation-stage orchestration. Model journals default to
`./runs` and can be selected with `--model-runs-dir` / SDK `model_runs_dir`.

For computational runs, `resume` returns a completed report or retries a known
failed execution within remaining limits. Scientific parents recover their fixed
child schedule, preserving completed observations. A seed whose worker was lost
before its job started is run then; a seed that had a job is never run again.
`reproduce` creates a linked
fresh run using pinned identities; the command name alone establishes no
scientific conclusion. Cancellation requests are distinct from confirmed
termination. Reconciliation inspects only recorded exact jobs; `--terminate`
explicitly removes them. Unknown work retains reservations. Resource accounting
uses lifecycle wall time and a conservative CPU-time upper bound, not measured
CPU consumption or a provider invoice.

## Verification evidence and remaining limits

The demo has a separate reproducible release pipeline. Its production assets
bundle locked application dependencies locally and carry GitHub source and file
hashes. CI exercises the demo in desktop and mobile Chromium with external
requests blocked, then saves the exact validated artifact for Site
publication. See [demo deployment](deployment/demo/README.md) for build,
verification, artifact retention, and publication commands.

The release core gate passed **572 tests** on 13 November 2026 in an isolated
checkout of commit `4779b6a`, with real Docker tests enabled; the
public verification summary is [docs/verification.json](docs/verification.json).
The full local release JUnit report remains at `runs/frozen-release-test-results.xml`.
Editable installation reported `0.4.0a2`, and compilation passed. The
local `runs/swarm-validation.json` receipt records the checks and artifact
hashes. Full local receipts are intentionally excluded from GitHub and deployment.

The final unrestricted hardening gate passed **577 tests with no failures or
skips**, with Docker enabled and all fixture modules included, on the core at
commit `333784c`. All six real Docker cases ran: isolation/deadline checks, both
installed method examples, local worker-process transport, and a scientific
contract run. No fixes were needed after this run. The saved local report is
`runs/hardening-docker-final-test-results.xml`; `runs/hardening-validation.json`
records its hash, counts, command, and tested source identity. This completes the
previously interrupted final gate. Compilation, zero-call `doctor`, and executable
example validation also passed. The earlier restricted 480-test result remains
in `runs/hardening-local-test-results.xml` as historical evidence. These checks
supplement the pinned release gate above; they do not replace its stated scope.

GitHub Actions also passed for commit
[`e8838f4`](https://github.com/cal2020/Paper2Bench/commit/e8838f4344a87a40538f61bb65a0e640883446ee)
on 13 November 2026:
[Tests run 43553168548](https://github.com/cal2020/Paper2Bench/actions/runs/43553168548).
All five jobs completed successfully: the Python 3.10, 3.11, 3.12, and 3.13 unit
matrix and the Docker-enabled `isolation` job. The public verification summary
records the exact tested commit, run, and job identities separately from the
local test receipts.

```bash
.venv/bin/python -m pytest -q
P2B_DOCKER_TESTS=1 .venv/bin/python -m pytest -q
```

Grounded drafting, declared scoring and `build-task` were added on 24 December 2026 and
tested in a restricted Linux workspace on Python 3.13: **1,033 passed, 12 skipped, 2 failed**.
Both failures were missing packages there (`huggingface_hub`, and this package itself not
being installed for the MCP subprocess test), and both occurred before the change. The 361
tests that cover this change also passed on Python 3.11 and 3.12. Not exercised: a real
model, real PDF text extraction (`pymupdf` was unavailable, so tests supply the text),
Docker execution and Python 3.10. Two measurements are ready for a real model and have only
been run against a scripted one: `scripts/measure_model_drafts.py` (does grounding improve
drafts?) and `scripts/measure_second_reader.py` (does a second model catch the mistakes of
wording that the checker misses?). `examples/runtime.measure-local.yaml` fits both.

Actual CLI runs completed linear fitting (MSE 0), knapsack (objective 12 checked
by the independent oracle), fixed three-seed synthetic scientific orchestration,
completed-run resume, and linked fresh execution. The local Ollama Llama 3.2 text
probe passed with a stable server-reported digest; its bounded receipt is
summarized in the public verification summary (full local receipt:
`runs/certification/swarm-cli-local.json`). A real
Docker → file broker → local Llama → fresh Docker round trip passed with worker
networking disabled, one durable model call, and zero calls on receipt replay;
the public verification summary records that scope. These checks do not demonstrate that Llama can complete a
paper-authoring or reproduction task.

Tests also cover HTTP protocol fixtures, strict scoring, source/import bounds,
credential/curator denial, SSRF/redirects, cancellation, persistent reservations,
restart behavior, worker deadlines, evidence citations, protocol contradictions,
and output tampering. Fixture tests make no billable provider calls. Hosted model
accounts, external SSH, and physical NVIDIA execution remain untested here.
Cluster scheduling, full training/simulation integrations, real expert
calibration studies, paper-family holdouts, authenticated team hosting, and
general scientific reproduction remain further work.

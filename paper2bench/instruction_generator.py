"""Generate instruction.txt from a paper PDF via YAML extraction + template rendering."""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Optional

import yaml

from .llm import chat
from .pdf_utils import extract_text_from_pdf
from .tree_parser import bare_backslashes_doubled, without_reasoning



# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Shared rules (injected into every extraction prompt)
# ---------------------------------------------------------------------------

_SHARED_RULES = """\
Shared rules for dataset / reference extraction:

- A **dataset** must have a proper-noun or acronym name (e.g., "QM9", "GSM8K",
  "MMLU", "NaturalQuestions", "Materials Project"). Record it under `datasets:`
  whenever you have a name for it -- regardless of whether the paper happens
  to cite the originating publication alongside.
- The `references:` list is **only** for data sources where the paper offers
  *no name and no description at all*, just a bare author-year citation
  ("we used the data from <Author> <Year>") -- nothing else identifies the
  resource. This is rare; most papers describe the data they use.
- DO NOT add an entry to `references:` for a paper that merely *introduced*
  a dataset you have already listed in `datasets:`. The dataset itself is
  enough; the citation is redundant.
- DO NOT add citations of related work, baseline methods, training-data
  origins, or prior benchmarks to `references:`. Those belong in the paper's
  bibliography, not in this extraction.
- If you have nothing that meets the above bar, omit `references:` entirely
  (or emit an empty list).
- For HuggingFace loaders, emit your best-guess repo ID even if you are not
  100% certain (e.g. "cais/mmlu", "openai/gsm8k", "Anthropic/hh-rlhf").
  Downstream validation drops invalid IDs and a fallback resolver retries
  the lookup, so a real guess beats giving up. Only fall back to
  `source: unknown` when you genuinely have no candidate. Always include a
  clear, distinctive `name:` (the published dataset name) so the resolver
  can search by it.
- For programmatically-generated data, use `source: synthetic` and write a
  real generation snippet (not a placeholder like `pass` or `np.random.rand`).
- Never fabricate model IDs.  If the paper does not name a HuggingFace or API
  model, leave the list empty rather than inventing one.
- Do NOT include conclusions, results, metrics, prompt templates, or
  experimental procedures -- the agent must design those itself.
- Always include "Do NOT use web search" and "Run FULL end-to-end experiments"
  in `constraints`.
- Output ONLY valid YAML (no preamble, no markdown fences, no commentary).
"""


# ---------------------------------------------------------------------------
# Paper-type-specific prompts
# ---------------------------------------------------------------------------

EXTRACT_YAML_PROMPT_LLM_EVAL = """\
You are an expert benchmark engineer.  The paper you are given is an
**evaluation of existing language models or AI systems on a task**.  Your
job is to extract the resources the paper used to evaluate models, so that
an AI agent can design its own experiments answering the same research
question.

Output ONLY valid YAML with this schema:

```
task_id: <snake_case identifier>
paper_type: llm_evaluation
research_question: "<the provided research question, verbatim -- ALWAYS wrap in double quotes>"
models:
  api:          # models available via API (use exact API model IDs)
    - gpt-4o
  huggingface:  # models to load via HuggingFace (use exact repo IDs)
    - meta-llama/Llama-3.1-8B-Instruct
api_key_var: OPENAI_API_KEY
budget_per_model: 1000
datasets:
  - name: "<dataset name>"
    source: huggingface           # huggingface | local | synthetic | unknown
    loader: |
      <Python code snippet -- omit if source is 'unknown'>
    description: "<what the data is, not how to use it>"
references:
  - "<RARE: only an author-year citation that the paper offers as a data source with no name and no description; usually omit this section entirely>"
constraints:
  - "Do NOT use web search"
  - "Run FULL end-to-end experiments"
```

""" + _SHARED_RULES


EXTRACT_YAML_PROMPT_NOVEL_ARCH = """\
You are an expert benchmark engineer.  The paper you are given introduces a
**new model, method, or architecture** that must be implemented and trained.
Your job is to extract the resources needed to reproduce (or re-derive) the
paper's central contribution, so that an AI agent can design and run its own
experiments testing the same research question.

Output ONLY valid YAML with this schema:

```
task_id: <snake_case identifier>
paper_type: novel_architecture
research_question: "<the provided research question, verbatim -- ALWAYS wrap in double quotes>"
proposed_method:
  name: "<short name of the new architecture / method>"
  summary: "<one-paragraph description of what it is>"
  key_components:
    - "<component 1 -- the essential pieces an implementation must include>"
baselines:                       # existing methods the paper compares against
  - "<baseline name>"
reference_implementation:        # FRAMEWORK HINTS ONLY, never URLs or repos
  - "<framework / library name only, e.g. 'PyTorch', 'JAX', 'PyTorch Geometric'. NEVER a URL, NEVER a GitHub or HuggingFace repo, NEVER the source paper's own codebase. Omit the section entirely if the paper does not mention a specific framework.>"
datasets:
  - name: "<dataset name>"
    source: huggingface          # huggingface | local | synthetic | unknown
    loader: |
      <Python code snippet -- omit if source is 'unknown'>
    description: "<what the data is, not how to use it>"
references:
  - "<RARE: only an author-year citation that the paper offers as a data source with no name and no description; usually omit this section entirely>"
compute_hint: "<rough compute scale from the paper, e.g. 'single GPU, <24h'>"
constraints:
  - "Do NOT use web search"
  - "Run FULL end-to-end experiments"
  - "Implement the proposed method yourself -- do not import it from a library
    that bundles the paper's exact code."
```

""" + _SHARED_RULES


EXTRACT_YAML_PROMPT_EMPIRICAL = """\
You are an expert benchmark engineer.  The paper you are given is an
**observational or analytical study** -- it neither evaluates existing models
on a task nor proposes a new architecture.  Your job is to extract the
empirical resources the paper used, so that an AI agent can design and run
its own study answering the same research question.

Output ONLY valid YAML with this schema:

```
task_id: <snake_case identifier>
paper_type: empirical_study
research_question: "<the provided research question, verbatim -- ALWAYS wrap in double quotes>"
study_type: "<e.g. dataset audit, meta-analysis, training-data study>"
data_sources:                    # primary corpora / logs / measurement sources
  - name: "<source name>"
    source: huggingface          # huggingface | local | synthetic | unknown
    loader: |
      <Python code snippet -- omit if source is 'unknown'>
    description: "<what the data is>"
analytical_tools:                # libraries / techniques used, if any
  - "<tool name>"
references:
  - "<RARE: only an author-year citation that the paper offers as a data source with no name and no description; usually omit this section entirely>"
constraints:
  - "Do NOT use web search"
  - "Run FULL end-to-end experiments"
```

""" + _SHARED_RULES


# Backwards-compatible alias -- legacy callers get the LLM-eval prompt.
EXTRACT_YAML_PROMPT = EXTRACT_YAML_PROMPT_LLM_EVAL


_PROMPT_BY_TYPE = {
    "llm_evaluation": EXTRACT_YAML_PROMPT_LLM_EVAL,
    "novel_architecture": EXTRACT_YAML_PROMPT_NOVEL_ARCH,
    "empirical_study": EXTRACT_YAML_PROMPT_EMPIRICAL,
}


# ---------------------------------------------------------------------------
# Default template path
# ---------------------------------------------------------------------------

_DEFAULT_TEMPLATE = Path(__file__).parent / "templates" / "default.txt"


# ---------------------------------------------------------------------------
# YAML extraction
# ---------------------------------------------------------------------------

def extract_yaml_from_pdf(
    pdf_path: str,
    research_question: str,
    task_id: str,
    model: str = "gpt-4o",
    api_key: Optional[str] = None,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    tree_json_path: Optional[str] = None,
    paper_type: str = "llm_evaluation",
    validate_hf_loaders: bool = True,
) -> str:
    """Read a paper PDF and extract structured YAML config via LLM.

    ``paper_type`` selects the extraction prompt
    (``llm_evaluation`` | ``novel_architecture`` | ``empirical_study``).
    When ``validate_hf_loaders`` is True, the returned YAML is post-processed:
    any dataset whose claimed HuggingFace ID does not resolve against the
    Hub is demoted to ``source: unknown`` (and its loader stripped), so
    downstream agents know not to trust a hallucinated path.
    """
    prompt = _PROMPT_BY_TYPE.get(paper_type, EXTRACT_YAML_PROMPT_LLM_EVAL)

    paper_text = extract_text_from_pdf(pdf_path)
    if not paper_text.strip():
        raise ValueError(f"No text could be extracted from {pdf_path}")

    user_message = (
        f"TASK ID: {task_id}\n\n"
        f"PAPER TYPE: {paper_type}\n\n"
        f"RESEARCH QUESTION: {research_question}\n\n"
        "---\n\n"
        "FULL PAPER TEXT:\n\n"
        f"{paper_text}"
    )

    if tree_json_path:
        tree_path = Path(tree_json_path)
        if tree_path.exists():
            with open(tree_path, encoding="utf-8") as f:
                tree = json.load(f)
            user_message += (
                "\n\n---\n\n"
                "RESEARCH-PROBLEM TREE:\n\n"
                f"```json\n{json.dumps(tree, indent=2)}\n```"
            )
        else:
            print(f"[warn] Tree JSON not found at {tree_json_path}, skipping.")

    response = chat(
        model=model,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_message},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
        api_key=api_key,
    )
    raw_output = without_reasoning(response.content)
    print(
        f"Tokens  --  input: {response.input_tokens}  |  "
        f"output: {response.output_tokens}  |  "
        f"total: {response.total_tokens}  |  provider: {response.provider}"
    )

    # Strip markdown fences if present, and any words around a single block
    blocks = re.findall(r"^```(?:ya?ml|json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*$", raw_output, flags=re.MULTILINE | re.DOTALL | re.IGNORECASE)
    if len(blocks) == 1 and re.search(r"^(?:[A-Za-z_]\w*:|\{)", blocks[0], flags=re.MULTILINE):
        cleaned = blocks[0]
    else:
        cleaned = re.sub(r"^```(?:ya?ml)?\s*\n", "", raw_output, flags=re.MULTILINE)
        cleaned = re.sub(r"\n```\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\t+", lambda tabs: "  " * len(tabs.group(0)), cleaned, flags=re.MULTILINE)  # YAML refuses a tab there.
    cleaned = cleaned.strip()

    # "$\beta$" in double quotes would lose its first letter to an escape.
    cleaned = re.sub(r'(?m)^ *(?:- +)*(?:- +|[A-Za-z_][\w-]*:[ \t]+)"[^\n]*"[ \t]*$', lambda m: bare_backslashes_doubled(m.group(0)), cleaned)
    cleaned = _quote_unparseable_scalars(cleaned)
    cleaned = _keep_given_values(cleaned, {
        "task_id": task_id, "paper_type": paper_type, "research_question": research_question})

    if validate_hf_loaders:
        cleaned = _validate_hf_loaders(cleaned)
        cleaned = resolve_unknown_datasets(cleaned, model=model, api_key=api_key)
        cleaned = find_external_dataset_links(cleaned, model=model, api_key=api_key, paper_text=paper_text)

    return cleaned


_SCALAR_LINE = re.compile(r"^(\s*(?:- +)*(?:[A-Za-z_][\w-]*:[ \t]+)?)(\S.*?)[ \t]*$")


def _quote_unparseable_scalars(yaml_text: str) -> str:
    """If the YAML fails to parse, quote the value on each line the parser
    stops at and retry. LLMs frequently emit `research_question: RQ1: Do X...`,
    which YAML reads as a nested mapping, or `description: "QM9" molecules`.
    Text that still does not parse is returned unchanged.
    """
    lines, quoted = yaml_text.splitlines(), set()
    while True:
        try:
            _load_plain("\n".join(lines))
            return "\n".join(lines) if quoted else yaml_text
        except yaml.MarkedYAMLError as error:
            number = error.problem_mark.line if error.problem_mark else len(lines)
        except yaml.YAMLError:
            return yaml_text
        match = _SCALAR_LINE.match(lines[number]) if number < len(lines) and number not in quoted else None
        if not match or not match.group(1).strip():  # Neither a "key: value" nor a "- item" line.
            return yaml_text
        lines[number] = match.group(1) + _quoted(match.group(2))
        quoted.add(number)


def _quoted(value: str) -> str:
    """The value as one double-quoted YAML string, without quotes it already has around it."""
    inner = value[1:-1]
    if value[0] in "\"'" and len(value) > 1 and value.endswith(value[0]):
        before, another, after = inner.partition(value[0])
        # `"a "b" c"` is one quoted text; `"a" and "b"` only starts and ends with a quoted word.
        if not another or not before or before[-1] in " ([-/" or after[:1].isalnum():
            value = inner
    return json.dumps(value, ensure_ascii=False)


class _PlainLoader(yaml.SafeLoader):
    """YAML without its silent changes: 80:20 is not 4820, 3.10 is not 3.1, `no` is
    a word, a date is text, and a list written twice does not lose its first half."""

    def construct_mapping(self, node, deep=False):
        names = [key.value for key, _ in node.value if isinstance(key, yaml.ScalarNode)]
        restated = names.count("task_id") > 1  # A second version of the whole config replaces the first.
        kept, places = [], {}
        for key, value in node.value:
            name = key.value if isinstance(key, yaml.ScalarNode) else None
            if name is None or name not in places:
                places[name] = len(kept)
                kept.append((key, value))
                continue
            self.repeated = [*getattr(self, "repeated", ()), name]
            earlier = kept[places[name]][1]
            if isinstance(earlier, yaml.SequenceNode) and isinstance(value, yaml.SequenceNode) and not restated:
                value = yaml.SequenceNode(value.tag, earlier.value + value.value, value.start_mark, value.end_mark)
            kept[places[name]] = (key, value)
        node.value = kept
        return super().construct_mapping(node, deep=deep)


_PlainLoader.yaml_implicit_resolvers = {
    first: [(tag, pattern) for tag, pattern in pairs if tag.endswith((":null", ":merge"))]
    for first, pairs in yaml.SafeLoader.yaml_implicit_resolvers.items()}
for _tag, _pattern, _first in (("bool", r"(?:true|True|TRUE|false|False|FALSE)$", "tTfF"), ("int", r"[-+]?(?:0|[1-9][0-9]*)$", "-+0123456789"),
                               ("float", r"(?:[-+]?(?:0|[1-9][0-9]*)\.(?:0|[0-9]*[1-9])|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$", "-+.0123456789")):
    _PlainLoader.add_implicit_resolver("tag:yaml.org,2002:" + _tag, re.compile(_pattern), list(_first))


def _load_plain(yaml_text: str, *, report: bool = False):
    loader = _PlainLoader(yaml_text)
    try:
        data = loader.get_single_data()
    finally:
        loader.dispose()
    for name in dict.fromkeys(getattr(loader, "repeated", ())) if report else ():
        print(f"[warn] The model wrote {name!r} more than once; check the saved configuration")
    return data


def _reads_as(yaml_text: str, config: dict) -> bool:
    try:
        return yaml.safe_load(yaml_text) == config
    except (yaml.YAMLError, ValueError):  # Such as the date 2020-13-45.
        return False


def _keep_given_values(yaml_text: str, given: dict) -> str:
    """Put back the values the caller gave, which the model only has to repeat.

    The question is printed in the public instruction and the paper type picks
    its template, so a reworded copy could show the agent a result of the paper
    or give it the wrong kind of task. A faithful reply is returned unchanged,
    unless YAML would change one of its values (see ``_PlainLoader``).
    """
    try:
        config = _load_plain(yaml_text, report=True)
    except yaml.YAMLError:
        return yaml_text
    if isinstance(config, dict) and len(config) == 1:  # The whole config under one name, such as `config:`.
        [inner] = config.values()
        if isinstance(inner, dict) and set(given) & set(inner):
            config = inner
    if not isinstance(config, dict) or (all(config.get(key) == value for key, value in given.items()) and _reads_as(yaml_text, config)):
        return yaml_text
    return yaml.safe_dump({**given, **config, **given}, sort_keys=False, allow_unicode=True)


# ---------------------------------------------------------------------------
# HF loader validation
# ---------------------------------------------------------------------------

def _offline_resource_validation(yaml_text):
    from .runtime_config import get_context
    context = get_context()
    if context and context.config.policy.get("data_egress") == "local_only":
        try:
            config = yaml.safe_load(yaml_text)
        except yaml.YAMLError:
            return yaml_text  # Kept for editing by hand, as without this policy.
        if not isinstance(config, dict):
            raise ValueError("Task configuration must be a mapping")
        config["resource_validation"] = {"status": "not_run", "reason": "local_only"}
        return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    return None


# load_dataset("csv", data_files=...) reads files; no Hub repository has these names.
_FILE_BUILDERS = frozenset("json csv parquet arrow text xml pandas sql imagefolder audiofolder videofolder webdataset".split())


def _validate_hf_loaders(yaml_text: str) -> str:
    """Demote any dataset claiming a HuggingFace source whose ID does not
    resolve on the Hub to ``source: unknown`` (and strip its loader).

    This catches hallucinations like ``salesforce/uniref90_bfd30`` that an
    agent would waste time trying to load.  Silently no-ops if the
    ``huggingface_hub`` package or network is unavailable.
    """
    offline = _offline_resource_validation(yaml_text)
    if offline is not None:
        return offline
    try:
        import yaml as _yaml
        from huggingface_hub import HfApi
        from huggingface_hub.utils import RepositoryNotFoundError
    except ImportError:
        return yaml_text

    try:
        config = _yaml.safe_load(yaml_text)
    except Exception:
        return yaml_text
    if not isinstance(config, dict):
        return yaml_text

    # Both schemas use the same dataset shape under different keys.
    for key in ("datasets", "data_sources"):
        items = config.get(key)
        for item in items if isinstance(items, list) else [items]:
            if not isinstance(item, dict):
                continue
            source = _text(item.get("source")).lower()
            if source not in {"huggingface", "hugging face", "hf"}:
                if item.get("loader") and source not in {"synthetic", "unknown", "external"}:
                    item["loader_checked"] = False  # Nothing here can check it.
                continue
            loader = str(item.get("loader") or "")
            named = re.findall(r'load_dataset\(\s*(?:path\s*=\s*)?["\']([^"\']+)["\']', loader)
            confirmed = bool(named)
            for ds_id in named:
                if ds_id in _FILE_BUILDERS:
                    confirmed = False
                    continue
                try:
                    HfApi().dataset_info(ds_id)
                except RepositoryNotFoundError:
                    print(f"[validate] HF dataset '{ds_id}' not found, "
                          "demoting to source: unknown")
                    item["source"] = "unknown"
                    item.pop("loader", None)
                    break
                except Exception as e:
                    # Network errors etc. -- keep the loader, but say so.
                    print(f"[validate] skipped HF check for '{ds_id}': {e}")
                    confirmed = False
            item.pop("loader_checked", None)
            if item.get("loader") and not confirmed:
                item["loader_checked"] = False

    return _yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


# ---------------------------------------------------------------------------
# HF Hub auto-resolution for source: unknown datasets
# ---------------------------------------------------------------------------

_HF_RESOLVE_PROMPT = """\
You are a HuggingFace Hub expert. Given a list of dataset names with brief
descriptions, return the canonical HuggingFace Hub repository ID for each
dataset (or null when no widely-used HF release exists for it).

Rules:
- Use the exact published repo ID (e.g. "cais/mmlu", "openai/gsm8k",
  "trivia_qa", "Anthropic/hh-rlhf", "THUDM/AgentBench").
- If the "dataset" describes paper-internal data (a user study, a survey
  the authors collected, transcripts they annotated, etc.) return null --
  it is not on the Hub.
- If you are not confident a real Hub repo exists, return null. Do NOT
  invent IDs; downstream validation will reject them and we'd rather have
  null than a hallucination.

Output ONLY a JSON object mapping each input name to a string ID or null.
No commentary, no markdown.
"""


def _is_paper_internal_data(name: str, description: str = "") -> bool:
    """Heuristic: does the 'dataset' describe paper-internal experimental data
    (e.g. a user study) rather than a published dataset?"""
    blob = f"{name} {description}".lower()
    bad_phrases = (
        "user study", "survey response", "post-study", "human evaluation",
        "questionnaire", "interview", "annotated by the authors", "we collected",
        "participants", "our annotators", "in-house",
    )
    return any(p in blob for p in bad_phrases)


def resolve_unknown_datasets(yaml_text: str, model: str = "gpt-4o", api_key: Optional[str] = None) -> str:
    """Look up a HuggingFace Hub repo ID for every dataset with
    ``source: unknown``. Promotes confirmed matches to ``source: huggingface``
    with a generated ``load_dataset(...)`` loader. No-ops if the LLM call,
    JSON parse, or HF validation fails.

    Strategy:
      1. Collect all unknown datasets in one task_config (skip clearly
         paper-internal ones via name/description heuristic).
      2. One LLM call returns a {name -> hf_id_or_null} mapping.
      3. Each suggested ID is verified with ``HfApi().dataset_info()``;
         hallucinations are dropped.
    """
    offline = _offline_resource_validation(yaml_text)
    if offline is not None:
        return offline
    try:
        import yaml as _yaml
        from huggingface_hub import HfApi
        from huggingface_hub.utils import RepositoryNotFoundError
    except ImportError:
        return yaml_text

    try:
        config = _yaml.safe_load(yaml_text)
    except Exception:
        return yaml_text
    if not isinstance(config, dict):
        return yaml_text

    unknowns: list[dict] = []
    for key in ("datasets", "data_sources"):
        items = config.get(key) or []
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            if _text(item.get("source")).lower() != "unknown":
                continue
            name = _text(item.get("name"))
            desc = _text(item.get("description"))
            if not name or _is_paper_internal_data(name, desc):
                continue
            unknowns.append(item)

    if not unknowns:
        return yaml_text

    user_msg = "Resolve these dataset names to HuggingFace Hub IDs:\n\n"
    for it in unknowns:
        name = _text(it["name"])
        desc = _text(it.get("description"))[:200]
        user_msg += f"- {name}: {desc}\n"

    try:
        response = chat(
            model=model,
            messages=[
                {"role": "system", "content": _HF_RESOLVE_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=600,
            temperature=0.0,
            api_key=api_key,
        )
        raw = response.content.strip()
        raw = re.sub(r"^```(?:json)?\s*\n", "", raw, flags=re.MULTILINE)
        raw = re.sub(r"\n```\s*$", "", raw, flags=re.MULTILINE).strip()
        suggestions = json.loads(raw)
        if not isinstance(suggestions, dict):
            return yaml_text
    except Exception as e:
        print(f"[hf-resolve] LLM call failed: {e}")
        return yaml_text

    api = HfApi()
    changed = False
    for it in unknowns:
        name = _text(it["name"])
        suggested = suggestions.get(name)
        if not suggested or not isinstance(suggested, str):
            continue
        try:
            api.dataset_info(suggested)
        except RepositoryNotFoundError:
            print(f"[hf-resolve] {name!r} -> {suggested!r} (not on Hub, skipped)")
            continue
        except Exception as e:
            print(f"[hf-resolve] HF check failed for {suggested!r}: {e}")
            continue
        it["source"] = "huggingface"
        it["loader"] = (
            "# Found by name: this repository exists, but that it holds this dataset was not checked.\n"
            "from datasets import load_dataset\n"
            f"ds = load_dataset({suggested!r})\n"
        )
        changed = True
        print(f"[hf-resolve] {name!r} -> {suggested}")

    if not changed:
        return yaml_text
    return _yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


# ---------------------------------------------------------------------------
# External link discovery (GitHub repos, project pages) for unknowns
# the HF resolver couldn't place
# ---------------------------------------------------------------------------

_EXTERNAL_LINK_PROMPT = """\
You are a dataset locator. For each dataset name (with brief description),
return the most authoritative public URL where the dataset (or instructions
to obtain it) lives.

Preferred URL kinds, in order:
- "github"  -- a GitHub repo that hosts the data or its loader scripts
- "website" -- the dataset's official project page
- "paper"   -- arxiv / ACL / OpenReview page if it is the canonical source
- null      -- if the dataset is paper-internal (a user study the authors
               collected, transcripts they annotated, an in-house corpus,
               etc.) OR you don't know a specific real URL

Hard rules:
- Do NOT invent URLs. If you are not confident a real URL exists, return null.
  We will validate every URL with an HTTP request and drop the ones that 404.
- Do NOT return generic search-engine URLs (e.g. google.com/search?q=...).
- Prefer https:// over http://.

Output ONLY a JSON object mapping each input name to an object:
  {"<name>": {"url": "<https://...>" | null, "kind": "github|website|paper" | null}}
No commentary, no markdown.
"""


def _url_reachable(url: str, timeout: float = 6.0) -> bool:
    from .network import url_reachable
    return url_reachable(url, timeout=timeout)


# The stamp arXiv prints on the first page, with its date, names the paper itself and not a cited one.
_ARXIV_STAMP = re.compile(r"arXiv:(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?\s*\[[^\]\n]+\]\s*\d{1,2}\s+[A-Z][a-z]{2}\s+\d{4}")


def find_external_dataset_links(yaml_text: str, model: str = "gpt-4o", api_key: Optional[str] = None, paper_text: str = "") -> str:
    """For each dataset still ``source: unknown``, ask an LLM for an
    authoritative public URL (GitHub / project page / arxiv) and validate
    it with an HTTP request. Confirmed URLs are written into the dataset
    entry as ``source: external`` plus a ``url:`` field, so the renderer
    can show the agent where to fetch the data.

    Skips datasets whose name/description looks paper-internal. With
    ``paper_text``, a link to that paper is refused: it would hand the agent
    the results it is asked to find.
    """
    offline = _offline_resource_validation(yaml_text)
    if offline is not None:
        return offline
    try:
        import yaml as _yaml
    except ImportError:
        return yaml_text

    try:
        config = _yaml.safe_load(yaml_text)
    except Exception:
        return yaml_text
    if not isinstance(config, dict):
        return yaml_text

    unknowns: list[dict] = []
    for key in ("datasets", "data_sources"):
        items = config.get(key) or []
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            if _text(item.get("source")).lower() != "unknown":
                continue
            name = _text(item.get("name"))
            desc = _text(item.get("description"))
            if not name or _is_paper_internal_data(name, desc):
                continue
            unknowns.append(item)

    if not unknowns:
        return yaml_text

    user_msg = "Find an authoritative URL for each of these datasets:\n\n"
    for it in unknowns:
        desc = _text(it.get("description"))[:200]
        user_msg += f"- {_text(it['name'])}: {desc}\n"

    try:
        response = chat(
            model=model,
            messages=[
                {"role": "system", "content": _EXTERNAL_LINK_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=800,
            temperature=0.0,
            api_key=api_key,
        )
        raw = response.content.strip()
        raw = re.sub(r"^```(?:json)?\s*\n", "", raw, flags=re.MULTILINE)
        raw = re.sub(r"\n```\s*$", "", raw, flags=re.MULTILINE).strip()
        suggestions = json.loads(raw)
        if not isinstance(suggestions, dict):
            return yaml_text
    except Exception as e:
        print(f"[external-link] LLM call failed: {e}")
        return yaml_text

    changed = False
    stamp = _ARXIV_STAMP.search(paper_text)
    for it in unknowns:
        name = _text(it["name"])
        sug = suggestions.get(name) or {}
        if not isinstance(sug, dict):
            continue
        url = sug.get("url")
        kind = _text(sug.get("kind")).lower() or "website"
        if not url or not isinstance(url, str) or not url.startswith(("http://", "https://")):
            continue
        if "google.com/search" in url or "bing.com/search" in url:
            continue
        if stamp and stamp.group(1) in url:
            print(f"[external-link] {name!r} -> {url} (the paper itself, skipped)")
            continue
        if not _url_reachable(url):
            print(f"[external-link] {name!r} -> {url} (unreachable, skipped)")
            continue
        repository = re.match(r"https?://(?:www\.)?github\.com/([\w.-]+/[\w.-]+?)(?:\.git)?(?:[/?#]|$)", url)
        if kind == "github" and not repository:
            kind = "website"
        it["source"] = "external"
        it["url"] = url
        it["url_kind"] = kind
        if kind == "github":
            it["loader"] = (
                f"# Clone the repo and follow its README to load the data:\n"
                f"# git clone https://github.com/{repository.group(1)}.git\n"
            )
        else:
            it["loader"] = (
                f"# Download instructions and data are at:\n# {url}\n"
            )
        changed = True
        print(f"[external-link] {name!r} -> {url}  ({kind})")

    if not changed:
        return yaml_text
    return _yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


# ---------------------------------------------------------------------------
# Template rendering
# ---------------------------------------------------------------------------

_TEMPLATE_DIR = Path(__file__).parent / "templates"
_TEMPLATE_BY_TYPE = {
    "llm_evaluation": _TEMPLATE_DIR / "default.txt",
    "novel_architecture": _TEMPLATE_DIR / "novel_architecture.txt",
    "empirical_study": _TEMPLATE_DIR / "empirical_study.txt",
}


_CODE_LINK = re.compile(r"://|\bwww\.|\bgit@|\b(?:github|gitlab|huggingface|bitbucket|hf)\.(?:com|org|co|io)\b", re.IGNORECASE)
_CODE_PATH = re.compile(r"[\w.-]+/[\w.-]+")  # "author/widget" is a repository, "PyTorch/XLA" is not.
_FRAMEWORKS = frozenset("""pytorch torch tensorflow keras jax flax numpy scipy scikit-learn sklearn python theano mxnet
 caffe matlab julia spark cuda java r""".split())


def _text(value) -> str:
    """One line of text for a field of any YAML type; empty when there is nothing to show."""
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(filter(None, map(_text, value)))
    if isinstance(value, dict):  # `- Gate: opens the layer` is a mapping to YAML.
        if value.get("name"):
            value = {_text(value["name"]): value.get("description") or value.get("summary") or value.get("role")}
        return "; ".join(": ".join(filter(None, (_text(key), _text(item)))) for key, item in value.items() if _text(item) or len(value) == 1)
    return re.sub(r"\s*\n\s*", " ", str(value).strip())


def _items(value) -> list:
    """The entries of a list field. A model may give one value alone, or leave some empty."""
    return [entry for entry in (value if isinstance(value, list) else [value]) if _text(entry)]


def render_instruction(config: dict, template_path: Optional[str] = None) -> str:
    """Render a task_config dict into an instruction.txt string using a template.

    If ``template_path`` is not provided, the template is auto-selected based
    on ``config['paper_type']`` (falling back to the default LLM-eval template).
    """

    question = _text(config.get("research_question")) if isinstance(config, dict) else ""
    if not question:
        raise ValueError("The task configuration needs a research_question")

    # --- Template selection ---
    if template_path:
        tpl_path = Path(template_path)
    else:
        tpl_path = _TEMPLATE_BY_TYPE.get(_text(config.get("paper_type")), _DEFAULT_TEMPLATE)
    template = tpl_path.read_text(encoding="utf-8")

    # --- Models / method section (schema depends on paper type) ---
    models_lines = []
    models = config.get("models")
    if config.get("proposed_method") or ("proposed_method" in config and not models):
        # novel_architecture schema
        method = config["proposed_method"]
        if not isinstance(method, dict):
            method = {"name": method}
        described = _text({"name": method.get("name"), "summary": method.get("summary")} if method.get("name") else method.get("summary"))
        if described:
            models_lines.append(f"- {described}")
        for comp in _items(method.get("key_components")):
            models_lines.append(f"  - Component: {_text(comp)}")
        for base in _items(config.get("baselines")):
            models_lines.append(f"- Baseline for comparison: {_text(base)}")
        for ref in _items(config.get("reference_implementation")):
            if not isinstance(ref, str):
                continue
            ref_clean = _text(ref)
            # Defense-in-depth: even though the extract prompt forbids
            # URLs/repos in reference_implementation, the LLM occasionally
            # ignores it. Drop anything that looks like a link.
            owner, slash, _ = ref_clean.lower().partition("/")
            if _CODE_LINK.search(ref_clean) or (slash and owner not in _FRAMEWORKS and _CODE_PATH.fullmatch(ref_clean)):
                continue
            models_lines.append(f"- Reference hint: {ref_clean}")
    elif config.get("analytical_tools"):
        # empirical_study schema
        for tool in _items(config["analytical_tools"]):
            models_lines.append(f"- {_text(tool)}")
    elif isinstance(models, dict):
        # llm_evaluation schema
        api_models = _items(models.get("api"))
        if api_models:
            models_lines.append("- " + " and ".join(map(_text, api_models)) + " via API")
        for hf in _items(models.get("huggingface")):
            models_lines.append(f"- Load with HuggingFace: {_text(hf)}")
    else:
        for model in _items(models):
            models_lines.append(f"- {_text(model)}")
    models_section = "\n".join(models_lines) if models_lines else "- (none specified -- the agent must choose appropriate tools)"

    # --- Datasets / data-sources section ---
    dataset_list = config.get("datasets") or config.get("data_sources")
    if isinstance(dataset_list, dict) and all(isinstance(entry, dict) for entry in dataset_list.values()):
        dataset_list = [{"name": key, **entry} for key, entry in dataset_list.items()]
    validation = config.get("resource_validation")
    skipped = isinstance(validation, dict) and validation.get("status") == "not_run"
    datasets_lines = []
    for ds in _items(dataset_list):
        if not isinstance(ds, dict):
            ds = {"name": ds}
        name = _text(ds.get("name")) or "Dataset"
        desc = _text(ds.get("description")) or name
        source = _text(ds.get("source")).lower()
        loader = str(ds.get("loader") or "").strip()

        if source == "unknown":
            datasets_lines.append(f"- {name}: {desc}  [loader unverified -- locate the data yourself]")
        elif source == "external":
            url = ds.get("url", "")
            kind = _text(ds.get("url_kind")) or "website"
            label = {"github": "GitHub repo", "paper": "Paper page",
                     "website": "Project page"}.get(kind, "Source")
            datasets_lines.append(f"- {name}: {desc}")
            if url:
                datasets_lines.append(f"  {label}: {url}")
            if loader:
                datasets_lines.append("  Setup:")
                for line in loader.split("\n"):
                    datasets_lines.append(f"    {line}")
        elif source == "synthetic":
            datasets_lines.append(f"- {name}: {desc}  [generate programmatically]")
            if loader:
                datasets_lines.append("  Generation code:")
                for line in loader.split("\n"):
                    datasets_lines.append(f"    {line}")
        elif loader:
            unchecked = "  [loader not checked]" if skipped or ds.get("loader_checked") is False else ""
            datasets_lines.append(f"- {name}: {desc}{unchecked}")
            datasets_lines.append("  Loading code:")
            for line in loader.split("\n"):
                datasets_lines.append(f"    {line}")
        else:
            datasets_lines.append(f"- {name}: {desc}")

    # Surface unverified citations so the agent knows about them.
    for ref in _items(config.get("references")):
        datasets_lines.append(f"- Referenced but not loaded: {_text(ref)}")

    datasets_section = "\n".join(datasets_lines) if datasets_lines else "- (no datasets specified)"

    # --- Constraints ---
    constraints = _items(config.get("constraints")) or [
        "You should **NOT** use any web search tool or try to answer the question "
        "based on your prior knowledge, but run **FULL** end to end experiment and "
        "draw conclusion from your experiment results."
    ]
    constraints_section = "\n".join(f"- {_text(c)}" for c in constraints)

    try:
        return template.format(
            research_question=question,
            models_section=models_section,
            budget_per_model=_text(config.get("budget_per_model")) or 1000,
            datasets_section=datasets_section,
            constraints_section=constraints_section,
        )
    except (KeyError, IndexError, ValueError) as error:
        raise ValueError(f"The template {tpl_path} has a brace that is not a placeholder ({error}); "
                         "write a literal brace as {{ or }}") from error


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate instruction.txt: 'extract' (PDF -> YAML) or 'render' (YAML -> txt)."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # --- extract mode ---
    ext = subparsers.add_parser("extract", help="Extract task config YAML from a paper PDF")
    ext.add_argument("--pdf", required=True, help="Path to the paper PDF")
    ext.add_argument("--research-question", required=True, help="The research question")
    ext.add_argument("--task-id", required=True, help="Task ID (snake_case)")
    ext.add_argument("--tree", default=None, help="Optional problem tree JSON")
    ext.add_argument("--model", default="gpt-4o", help="OpenAI model (default: gpt-4o)")
    ext.add_argument("--max-tokens", type=int, default=4096)
    ext.add_argument("--temperature", type=float, default=0.0)
    ext.add_argument("-o", "--output", required=True, help="Output YAML path")

    # --- render mode ---
    rnd = subparsers.add_parser("render", help="Render YAML config into instruction.txt")
    rnd.add_argument("--config", required=True, help="Path to task_config.yaml")
    rnd.add_argument("--template", default=None, help="Custom template file (default: built-in)")
    rnd.add_argument("-o", "--output", required=True, help="Output instruction.txt path")

    args = parser.parse_args()

    if args.mode == "extract":
        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        yaml_content = extract_yaml_from_pdf(
            str(pdf_path),
            research_question=args.research_question,
            task_id=args.task_id,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            tree_json_path=args.tree,
        )

        try:
            parsed = yaml.safe_load(yaml_content)
            if not isinstance(parsed, dict):
                raise ValueError("YAML did not parse to a dict")
        except Exception as e:
            print(f"[warn] LLM output may not be valid YAML: {e}")
            print("[warn] Saving raw output for manual editing.")

        output_path.write_text(yaml_content, encoding="utf-8")
        print(f"\nConfig saved to {output_path}")

    elif args.mode == "render":
        config_path = Path(args.config)
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")

        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        instruction = render_instruction(config, template_path=getattr(args, "template", None))
        output_path.write_text(instruction, encoding="utf-8")
        print(f"instruction.txt saved to {output_path}")


if __name__ == "__main__":
    main()

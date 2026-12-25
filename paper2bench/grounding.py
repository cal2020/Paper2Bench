"""Check a generated draft against the paper it came from.

Every check is deterministic: no model is called, and no model output can clear a
finding. The audit asks narrow questions it can answer from extracted text. Is
this number in the paper, attached to this parameter? Does this figure exist? Is
each critical requirement reflected in the plan? Does the public instruction give
away a result?

A clean audit means none of these checks failed. It does not mean the method is
described correctly; that still needs a reviewer.
"""
from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field

import yaml

from .bundles import canonical_json, public_config
from .evidence import EvidenceError, sha256, validate_index
from .source_facts import (EVERYDAY, Token, acronyms, adds_only, attachments, bindings, clauses, compact, content_terms, converted, denies, forbidden,
                           drops_only, exchanged, expand_acronyms, function_calls, functions, intervals, is_negated, is_parameter, lex,
                           limit_of, locator_labels, locators, metric_names, opposite_wording, proper_names, rival_unit,
                           rounds_to, same_filter, same_length_text, same_value, shares, swapped_order, swapped_values, term, unit_label, unit_of)

GROUNDING_PROTOCOL = "draft-grounding/v1"
MAX_DRAFT_CHARS = 256 * 1024
MAX_FINDINGS = 2000
MAX_COMPARISONS = 1_000_000         # draft sentences x requirements
COVERED_KINDS = frozenset({"method", "dataset", "metric", "hyperparameter", "resource", "constraint"})
# Chosen on examples/draft-checker/development: faithful drafts keep at least 0.68
# of a requirement's weighted wording, drafts that dropped it kept at most 0.51.
REWORDING_FLOOR = 0.6
NEARBY_TERMS = 2       # One shared word is too weak: papers reuse numbers for unrelated things.
_TRIVIAL = frozenset({0, 1, 2, 100})
# "REQ-3", not "R3": papers write (R2) for the coefficient of determination.
_TAG = re.compile(r"[\[(]\s*(REQ-[0-9]{1,4}(?:\s*[,;]\s*REQ-[0-9]{1,4})*)\s*[\])]")
_DECLARED = re.compile(r"\[\s*(?:assum|uncertain|unresolved|unspecified|not stated)|\b(?:not (?:stated|specified|given|reported) "
                       r"in the paper|paper does not (?:state|specify|give|report)|our (?:own )?(?:choice|assumption)|"
                       r"assumed value|we assume)\b", re.I)
# "Task 3" and "Step 2" number the draft's own parts, not the experiment.
_OWN_PARTS = frozenset(term(word) for word in ("experiment", "task", "step", "phase", "stage", "part", "item", "option",
                                                "question", "level", "version", "condition", "objective", "goal", "note",
                                                "research", "deliverable", "milestone", "bullet", "example", "subtask",
                                                "baseline", "plot", "file", "column", "figure", "table", "section",
                                                "comparison", "variant", "method", "metric")) | {"rq"}
_MADE_UP = frozenset(term(word) for word in ("synthetic", "simulated", "generated", "artificial", "toy", "random", "custom"))
# Words for the form of some data or of a tool. They name no particular one: "benchmark traces", "store statistics".
_FORMS = frozenset(term(word) for word in """benchmark trace log logger record recording statistic measurement observation reading archive file table
 counter harness suite script tool toolkit software package library program""".split())
_ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|figs?|eqs?|vs|al|approx|no|sec|tab|cf|resp|alg|def|thm|etc)\.$", re.I)
_SOFTWARE = frozenset(term(word) for word in ("python", "cuda", "pytorch", "numpy", "ubuntu", "scipy", "java", "release",
                                              "sklearn", "pandas", "jax", "tensorflow", "utf", "sha"))
_FAMILIAR = frozenset("""GPU CPU TPU RAM API JSON CSV YAML HTML HTTP HTTPS URL PDF NOT AND FULL TODO TBD LLM LLMS NLP GPUS CPUS
 SQL SGD ID IDS OK USE RUN DO NB PER ALL ANY MUST ONLY PASS FAIL TRUE FALSE NONE NAN INF ASCII UTC AI ML IID""".split())
_TOOLS = frozenset("""Python PyTorch TensorFlow Docker GitHub HuggingFace Hugging Face Markdown Linux Table Figure Section Appendix
 Algorithm Equation Task Experiment Step Phase Stage Results Method Methods Data Monday Tuesday Wednesday Thursday Friday Saturday Sunday
 January February March April June July August September October November December Greek Latin English Gaussian Bernoulli Poisson Bayesian
 Euclidean Markov Monte Carlo Boolean Cartesian Fourier Laplace""".split())
_PROTECTED_CONFIG = ("task_id", "paper_type", "research_question", "constraints", "budget_per_model", "api_key_var",
                     "resource_validation", "method_kind")
# Kind of finding: (times right, times wrong, papers it was right on). Counted from seven recorded runs on papers the
# checker had never seen; `scripts/measure_draft_checker.py --rounds` recounts it and a test keeps the two equal.
# A kind that never came up in those runs is not listed.
TRACK_RECORD = {
    "result_leak": (40, 0, 22), "wrong_unit": (7, 0, 7), "unknown_reference": (6, 0, 6), "reversed_meaning:metric": (4, 0, 3),
    "conflicting_value": (29, 3, 19), "incomplete_requirement:other_name": (1, 0, 1), "reversed_meaning:traded": (1, 0, 1),
    "reversed_meaning:limit": (14, 4, 12), "unsupported_value": (42, 14, 21), "reversed_meaning:exchanged": (3, 1, 3),
    "reversed_meaning:opposite": (31, 13, 19), "incomplete_requirement:missing": (92, 42, 29), "unsupported_name": (6, 3, 5),
    "unsupported_name:in_text": (13, 9, 12), "reversed_meaning:denial": (23, 18, 17), "reversed_meaning:only_dropped": (4, 4, 4),
    "omitted_requirement": (10, 13, 8), "incomplete_requirement:wording": (21, 47, 15), "reversed_meaning:lost_clause": (8, 18, 5),
    "value_out_of_context": (12, 42, 7), "unsupported_name:reworded": (4, 39, 4), "reversed_meaning:lost_detail": (0, 3, 0),
    "reversed_meaning:only_added": (0, 2, 0), "unproven_requirement": (0, 3, 0)}
LIMITATIONS = (
    "Checks compare numbers, names, references and wording; they do not prove that a method is described correctly.",
    "Only requirements that were extracted from the paper can be checked for omission.",
    "Text extraction can lose figures, tables, equations and superscripts.",
    "A clean audit still requires source review before scientific use.")


def blocks(right, wrong, papers):
    """A kind of finding may block a draft only if it was right at least nine times out of ten on papers the
    checker had never seen, and right on at least three of them. Any other kind asks a person to look."""
    return papers >= 3 and right >= 9 * wrong


class GroundingError(ValueError):
    """The audit inputs are malformed; distinct from a draft that fails."""


@dataclass
class _Occurrence:
    token: object
    names: frozenset
    terms: frozenset
    page: int
    sentence: int
    unit: str | None = None


@dataclass(eq=False)
class _Line:
    artifact: str
    location: str
    number: int
    text: str
    code: bool = False
    tokens: list = field(default_factory=list)
    terms: set = field(default_factory=set)
    functions: set = field(default_factory=set)
    cited: list = field(default_factory=list)
    declared: bool = False
    context: set = field(default_factory=set)
    intervals: set = field(default_factory=set)
    pointers: list = field(default_factory=list)
    proper: set = field(default_factory=set)
    shares: set = field(default_factory=set)        # "a tenth of its volume" gives 0.1
    evaluation: bool = False        # under a heading about metrics or evaluation
    _names: dict = field(default_factory=dict)

    def attached(self, position):
        if position not in self._names:
            self._names[position] = attachments(self.tokens, position)
        return self._names[position]

    def names(self, position):
        return self.attached(position)[0]


def _blank_tags(text):
    return _TAG.sub(lambda match: " " * len(match.group(0)), text)


class SourceView:
    """Numbers, names and references in one indexed paper, ready for lookup."""

    def __init__(self, index):
        self.index = validate_index(index)
        self.occurrences, self.by_value, self.by_name = [], {}, {}
        self.sentences = []             # (page, start, end, frozenset(terms), section)
        self.frequency = Counter()
        self._spans = {}
        for span in index["spans"]:
            self._spans.setdefault(span["page"], []).append(span)
        self._starts = {page: [span["start"] for span in spans] for page, spans in self._spans.items()}
        self.pages = {page["page"]: page["text"] for page in index["pages"]}
        document = "\n".join(self.pages.values())
        self.acronyms = acronyms(document)
        self.labels = locator_labels(document)
        self.plain = same_length_text(document)
        self.compact = compact(document)
        self.vocabulary = set()
        for page, text in self.pages.items():
            self._read_page(page, text)
        words = re.findall(r"[A-Za-z]+", self.plain)
        compounds = [part for word in words for part in re.split(r"(?i)(?<=^multi)(?=[a-z]{4})|(?<=^hyper)(?=[a-z]{4})|(?<=^auto)(?=[a-z]{4})", word)]
        self.initials = "".join(word[0].lower() for word in words)
        self.initials += " " + "".join(word[0].lower() for word in words if word.lower() not in {"a", "an", "the", "and", "or", "of", "in", "for", "to"})
        self.initials += " " + "".join(word[0].lower() for word in compounds) if len(compounds) != len(words) else ""
        self.words = {word.lower() for word in words}
        self._checked = {}

    def check(self, requirements):
        """Validated requirements, computed once per distinct list."""
        try:
            key = sha256(canonical_json(requirements))
        except (TypeError, ValueError, UnicodeError) as error:
            raise GroundingError("Requirements must be plain JSON data") from error
        if key not in self._checked:
            self._checked[key] = checked_requirements(requirements, self.index)
        return self._checked[key]

    def _read_page(self, page, text):
        tokens = lex(text).tokens
        # "2.2 Models" is a heading, not two point two models.
        headings = {match.end(1) for match in re.finditer(r"(?m)^[ \t]*([0-9]{1,2}(?:\.[0-9]{1,2}){0,3})\.?[ \t]+[A-Z][^\n.]{2,80}$",
                                                          same_length_text(text))}
        tokens = [token for token in tokens if token.kind != "number" or token.end not in headings]
        stated_shares = shares(same_length_text(text))
        groups, current = [], []
        for position, token in enumerate(tokens):
            current.append(position)
            following = tokens[position + 1] if position + 1 < len(tokens) else None
            gap = text[token.end:following.start] if following else ""
            ends = token.kind == "punct" and token.norm in {".", "?", "!"} and (
                following is None or following.text[:1].isupper() or following.kind == "symbol")
            if ends or "\n\n" in gap or len(current) >= 90:
                groups.append(current)
                current = []
        if current:
            groups.append(current)
        for group in groups:
            members = [tokens[position] for position in group]
            terms = content_terms(members + expand_acronyms(members, self.acronyms))
            self.vocabulary |= terms
            self.frequency.update(terms)
            number = len(self.sentences)
            start, end = members[0].start, members[-1].end
            self.sentences.append((page, start, end, frozenset(terms), self._section(page, start)))
            for low, high, value in stated_shares:
                if start <= low < end:
                    at = next(position for position in group if tokens[position].end > low)
                    near = content_terms(tokens[max(group[0], at - 18):min(group[-1] + 1, at + 19)])
                    self.by_value.setdefault(value, []).append(len(self.occurrences))
                    self.occurrences.append(_Occurrence(Token("number", low, high, text[low:high], readings=(value,), spelled=True),
                                                        frozenset(), frozenset(near), page, number))
            for position in group:
                if tokens[position].kind != "number":
                    continue
                low, high = max(group[0], position - 18), min(group[-1] + 1, position + 19)
                near = content_terms(tokens[low:high])
                names = bindings(tokens, position)
                entry = _Occurrence(tokens[position], frozenset(names), frozenset(near), page, number, unit_of(tokens, position))
                identity = len(self.occurrences)
                self.occurrences.append(entry)
                for value in entry.token.readings:
                    self.by_value.setdefault(value, []).append(identity)
                    if entry.token.percent:
                        self.by_value.setdefault(value / 100, []).append(identity)
                for name in names:
                    self.by_name.setdefault(name, []).append(identity)

    def _section(self, page, start):
        spans = self._spans.get(page, [])
        at = bisect_right(self._starts.get(page, []), start) - 1
        return spans[at]["section"] if at >= 0 else "unknown"

    def matching(self, token):
        """Source numbers that state the value this draft token claims."""
        candidates = set()
        for value in token.readings if token.ambiguous else token.readings[:1]:
            candidates.update(self.by_value.get(value, ()))
            if token.percent:
                candidates.update(self.by_value.get(value / 100, ()))
        return [self.occurrences[i] for i in sorted(candidates) if same_value(token, self.occurrences[i].token)]

    def restated(self, token, unit):
        """Source numbers that give the same quantity in another unit."""
        found = {i for other, value in converted(token, unit).items() for i in self.by_value.get(value, ()) if self.occurrences[i].unit == other}
        return [self.occurrences[i] for i in sorted(found)]

    def counts_once(self, name):
        """A counted noun the whole paper gives exactly one value, like "500 trees"."""
        if not name.startswith("#") or " " in name:
            return False
        stated = {entry.token.readings[0] for entry in self.named({name}) if not entry.token.spelled}
        return len(stated) == 1 and name[1:] not in _OWN_PARTS and name[1:] in self.vocabulary

    def named(self, names):
        return [self.occurrences[i] for i in sorted({i for name in names for i in self.by_name.get(name, ())})]

    def cite(self, page, start, end, *, limit=320):
        """Exact source text for a page range, clipped to its span and to a limit."""
        spans, starts = self._spans[page], self._starts[page]
        span = spans[max(0, bisect_right(starts, start) - 1)]
        low, high = max(start, span["start"]), min(max(end, start + 1), span["end"])
        if high - low > limit:
            high = low + limit
        text = self.pages[page]
        while low < high and text[low].isspace():
            low += 1
        while high > low and text[high - 1].isspace():
            high -= 1
        return {"span_id": span["id"], "page": page, "quote": text[low:high],
                "start": low - span["start"], "end": high - span["start"]}

    def cite_occurrence(self, occurrence):
        page, start, end, _, _ = self.sentences[occurrence.sentence]
        if end - start > 300:
            start = max(start, occurrence.token.start - 140)
            end = min(end, occurrence.token.end + 140)
            text = self.pages[page]
            while start > 0 and text[start - 1].isalnum():
                start -= 1
            while end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
                end += 1
        return self.cite(page, start, end)

    def find_name(self, name):
        """Locate a name as whole words, whatever its spacing or hyphenation."""
        pieces = re.findall(r"[^\W\d_]+|[0-9]+", same_length_text(name))
        if not pieces:
            return None
        pattern = r"(?<![A-Za-z0-9])" + r"[\W_]{0,4}".join(re.escape(piece) for piece in pieces) + r"(?![A-Za-z0-9])"
        for page, text in self.pages.items():
            match = re.search(pattern, same_length_text(text), re.I)
            if match:
                sentence = next((s for s in self.sentences if s[0] == page and s[1] <= match.start() < s[2]), None)
                if sentence and sentence[2] - sentence[1] <= 300:
                    return self.cite(page, sentence[1], sentence[2])
                return self.cite(page, max(0, match.start() - 80), match.end() + 80)
        squeezed = compact(name)
        if len(squeezed) >= 7 and squeezed in self.compact:
            return {"span_id": None, "page": None, "quote": name, "start": None, "end": None,
                    "note": "found_across_a_line_or_page_break"}
        return None

    def sentences_around(self, evidence):
        """Full source sentences that a requirement's quotes belong to."""
        spans = getattr(self, "_span_page", None)
        if spans is None:
            spans = self._span_page = {span["id"]: (span["page"], span["start"]) for span in self.index["spans"]}
        found = []
        for entry in evidence:
            page, offset = spans[entry["span_id"]]
            start, end = entry["start"] + offset, entry["end"] + offset
            found.extend(self.pages[page][low:high] for number, low, high, _, _ in self.sentences
                         if number == page and low < end and start < high)
        return found

    def best_sentence(self, terms):
        """The source sentence sharing the most distinctive terms."""
        best, score = None, 0.0
        for page, start, end, found, _ in self.sentences:
            shared = terms & found
            value = math.fsum(self.weight(item) for item in shared)
            if value > score:
                best, score = (page, start, end), value
        return self.cite(*best) if best else None

    def weight(self, item):
        rarity = 1.0 + math.log((len(self.sentences) + 1) / (self.frequency.get(item, 0) + 1))
        return rarity * (0.35 if item in EVERYDAY else 1.0)

    def listed_together(self, tokens):
        """Draft numbers that one source sentence also gives as a group."""
        numbers = [token for token in tokens if token.kind == "number" and not (token.spelled and token.readings[0] <= 2)]
        if len(numbers) < 3:
            return {}
        members = {}
        for token in numbers:
            for entry in {item.sentence: item for item in self.matching(token)}.values():
                members.setdefault(entry.sentence, {})[id(token)] = entry
        found = {}
        for group in members.values():
            if len(group) >= 3 and len(group) >= 0.6 * len(numbers):
                found.update(group)
        return found


def _config_lines(config):
    """Consequential fields of a task configuration, one line per claim."""
    lines = []

    def add(location, value, code=False):
        if isinstance(value, str) and value.strip():
            for offset, part in enumerate(value.splitlines()):
                for sentence in [part] if code else _sentences(part):
                    if sentence.strip():
                        lines.append(_Line("config", location, offset + 1, sentence, code))

    method = config.get("proposed_method")
    if isinstance(method, dict):
        add("proposed_method.summary", method.get("summary"))
        for position, item in enumerate(_strings(method.get("key_components"))):
            add(f"proposed_method.key_components[{position}]", item)
    for key in ("datasets", "data_sources"):
        for position, item in enumerate(config.get(key) or [] if isinstance(config.get(key), list) else []):
            if isinstance(item, dict):
                add(f"{key}[{position}].description", item.get("description"))
                add(f"{key}[{position}].loader", item.get("loader"), code=True)
    add("compute_hint", config.get("compute_hint"))
    add("study_type", config.get("study_type"))
    return lines


def _all_text(value):
    if isinstance(value, dict):
        return [text for key, item in value.items() if key != "research_question" for text in _all_text(item)]
    if isinstance(value, list):
        return [text for item in value for text in _all_text(item)]
    return [value] if isinstance(value, str) else []


def _strings(value):
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _sentences(text):
    """Split prose so a value is only matched against its own sentence."""
    if text.lstrip().startswith("|"):
        return [text]
    parts, start = [], 0
    for match in re.finditer(r"(?<=[.;!?])\s+(?=[A-Z0-9\[(`*_])", text):
        tail = text[max(start, match.start() - 12):match.start()]
        numbered = match.start() - start <= 8 and re.fullmatch(r"\s*(?:[-*+]\s+)?[0-9]{1,3}\.", text[start:match.start()])
        if not numbered and not _ABBREVIATION.search(tail):
            parts.append(text[start:match.start()])
            start = match.end()
    return parts + [text[start:]]


def _plan_lines(plan):
    lines, fenced = [], False
    for number, text in enumerate(plan.splitlines(), 1):
        if re.match(r"\s*(?:```|~~~)", text):
            fenced = not fenced
            continue
        indent = text[:len(text) - len(text.lstrip())]
        for position, sentence in enumerate([text] if fenced else _sentences(text)):
            if sentence.strip():
                lines.append(_Line("plan", f"line {number}", number, sentence if not position else indent + sentence, fenced))
    return lines


def _prepare(lines, defined):
    heading, parent, evaluation = set(), (0, set()), False
    for line in lines:
        line.cited = [tag for match in _TAG.finditer(line.text) for tag in re.findall(r"REQ-[0-9]+", match.group(1))]
        blanked = _blank_tags(line.text)
        line.pointers = [] if line.code else locators(blanked)
        # "Table 3" is a reference to check, not a measured 3.
        line.tokens = [token for token in lex(blanked).tokens if token.kind != "number" or not any(
            pointer.start <= token.start < pointer.end for pointer in line.pointers)]
        spelled_out = line.tokens + expand_acronyms(line.tokens, defined)
        line.terms = content_terms(spelled_out)
        line.functions = functions(spelled_out) | metric_names(line.tokens) | _defined(line.tokens, line.terms, defined)
        line.functions |= {"negative"} if any(token.norm == "minus" for token in line.tokens) else set()
        line.proper = set(proper_names(line.tokens, familiar=_FAMILIAR))
        line.intervals = intervals(blanked)
        line.shares = {value for _, _, value in shares(blanked)}
        line.declared = bool(_DECLARED.search(line.text))
        indent = len(line.text) - len(line.text.lstrip())
        if line.artifact == "plan" and re.match(r"\s*#", line.text):
            heading, parent = line.terms, (0, set())
            evaluation = bool(re.search(r"\b(?:evaluat|metric|measure|scor|outcome)", line.text, re.I))
        line.evaluation = evaluation
        # A nested "- 0.01" gets its meaning from the bullet above it.
        line.context = set(line.terms)
        if len(line.terms) < 3:
            line.context |= parent[1] if indent > parent[0] else set()
            line.context |= heading if len(line.context) < 2 else set()
        if line.terms and (indent <= parent[0] or not parent[1]):
            parent = (indent, line.terms)
    return lines


def _defined(tokens, terms, defined):
    """Terms the paper itself abbreviates, matched by short or long form."""
    found = set()
    present = {token.norm for token in tokens if token.kind in {"word", "name"} and token.text.isupper()}
    for short, long in defined.items():
        needed = content_terms(lex(long).tokens)
        if short in present or needed and len(needed & terms) >= max(2, math.ceil(0.75 * len(needed))):
            found.add("term:" + short)
    return found


def requirement_labels(requirements):
    """Short stable tags (REQ-1, REQ-2, ...) that a plan can cite."""
    return {item["id"]: f"REQ-{position}" for position, item in enumerate(requirements, 1)}


@dataclass
class _Wanted:
    """One number a requirement states, with what it is attached to."""
    token: object
    names: set
    explicit: set
    unit: str | None = None
    limit: str | None = None

    @property
    def text(self):
        return self.token.text


@dataclass
class _Anchors:
    """What a draft must carry to reflect one requirement."""
    numbers: list
    functions: set          # operators and named metrics: exact words, never paraphrased away
    terms: set              # distinctive wording, scored by rarity in the paper
    words: set              # all content wording, used only to decide what sits beside what
    signature: set          # the rarest of the terms
    intervals: set
    proper: dict            # names no paraphrase replaces, such as BM25


def _anchors(requirement, view, *, confirmed=True):
    """Read a requirement's anchors, keeping only what its own quote confirms."""
    def read(text):
        tokens = lex(text).tokens
        return tokens, tokens + expand_acronyms(tokens, view.acronyms)

    tokens, spelled_out = read(requirement["text"])
    quoted_numbers = [token for entry in requirement["evidence"] for token in lex(entry["quote"]).tokens if token.kind == "number"]
    # Quotes are often clipped to a phrase. Wording may come from the sentences
    # around them; numbers must come from the quote itself.
    around = [read(text)[1] for text in view.sentences_around(requirement["evidence"])]
    numbers = []
    for position, token in enumerate(tokens):
        if token.kind != "number" or (token.spelled and token.readings[0] <= 2):
            continue
        names, explicit = attachments(tokens, position)
        # A counted technical noun ("25 ms window") pins a value as firmly as "=".
        explicit = explicit | {name for name in names if name.startswith("#") and " " not in name and name[1:] not in EVERYDAY
                               and name[1:] in view.vocabulary}
        names = {name for name in names if not name.startswith("#")} | explicit
        if token.readings[0] in {0, 1} and not any(not name.startswith("#") for name in names) and not token.negative:
            continue  # An unattached 0 or 1 is everywhere; "beta1 = 0" is not.
        if confirmed and not any(same_value(token, other) for other in quoted_numbers):
            continue
        if not any(same_value(token, other.token) and token.negative == other.token.negative and names == other.names for other in numbers):
            numbers.append(_Wanted(token, names, explicit, unit_of(tokens, position), limit_of(requirement["text"], token)))
    operators = functions(spelled_out)
    words = content_terms(spelled_out) - operators
    defined = _defined(tokens, content_terms(tokens), view.acronyms)
    measures = metric_names(tokens)
    for short, long in view.acronyms.items():
        if "term:" + short in defined:
            measures -= metric_names(lex(long).tokens)      # "QWK" already stands for its kappa.
    needed = operators | measures | defined
    proper = {norm: text for norm, text in proper_names(tokens, familiar=_FAMILIAR).items()
              if norm not in view.acronyms and not metric_names([token for token in tokens if token.norm == norm])}
    if confirmed:
        needed &= set().union(*(functions(group) | metric_names(group) | _defined(group, content_terms(group), view.acronyms)
                                for group in around)) if around else set()
        quoted_names = set().union(*(set(proper_names(group, familiar=_FAMILIAR)) for group in around)) if around else set()
        proper = {norm: text for norm, text in proper.items() if norm in quoted_names}
        nearby = set().union(*(content_terms(group) for group in around)) if around else set()
        words = (words & nearby) or (words & view.vocabulary)
    common = max(3, len(view.sentences) * 0.25)
    terms = {item for item in words if view.frequency.get(item, 0) <= common} or words
    ranked = sorted(terms, key=lambda item: (-view.weight(item), item))[:8]
    technical = [item for item in ranked if item not in EVERYDAY] or ranked
    rarest = min((view.frequency.get(item, 0) for item in technical), default=0)
    signature = {item for item in technical if view.frequency.get(item, 0) <= rarest}
    return _Anchors(numbers, needed, set(ranked), words, signature, intervals(requirement["text"]), proper)


def _present(token, line_tokens):
    return any(other.kind == "number" and same_value(other, token) for other in line_tokens)


def _states(wanted, line, required=()):
    """How a draft line treats one required number.

    "attached": given for the same symbol or setting. "present": given, but not
    tied to anything. "rival": the same symbol or setting has another value,
    unless that value is one of the ``required`` numbers too.
    """
    found, rival, same_unit = None, False, False
    if any(same_value(Token("number", 0, 0, "", readings=(share,)), wanted.token) for share in line.shares):
        found = "present"
    for position, token in enumerate(line.tokens):
        if token.kind != "number":
            continue
        agrees = same_value(token, wanted.token) and (token.negative or not wanted.token.negative)
        if not agrees and wanted.unit and converted(token, unit_of(line.tokens, position)).get(wanted.unit) == wanted.token.readings[0]:
            return "attached"               # "an hour" for a required 60 minutes.
        names, explicit = line.attached(position)
        if agrees and wanted.names & names:
            return "attached"
        if agrees:
            found = "present"
            same_unit = same_unit or bool(wanted.unit) and wanted.unit == unit_of(line.tokens, position)
        explicit = explicit | {name for name in names if name.startswith("#")}
        rival = rival or (bool(wanted.explicit & explicit) and not agrees and not any(same_value(token, other.token) for other in required))
    if wanted.token.readings[0] == 0 and wanted.names and _switched_off(wanted.names, line):
        return "attached"
    return "rival" if rival else "attached" if same_unit else found


def _series(numbers, line):
    """Required numbers a line gives as the same run of three or more values.

    "Three layers of 256, 128 and 64 units" also counts the run, so "(256, 128, 64)"
    states the three as well.
    """
    wanted = [entry.token.readings[0] for entry in numbers]
    given = [token.readings[0] for token in line.tokens if token.kind == "number"]
    for length in range(len(wanted), 2, -1):
        for start in range(len(wanted) - length + 1):
            run = wanted[start:start + length]
            if len(set(run)) == length and any(given[at:at + length] == run for at in range(len(given) - length + 1)):
                return {i for i, value in enumerate(wanted) if start <= i < start + length or value == length}
    return set()


def _clause_with(text, wanted):
    """The clause of a line that holds one number, so a neighbour's verb is not read into it."""
    parts = re.split(r"[;,.]\s+|\s+and\s+(?=[a-z]+\s)", text)
    return next((part for part in parts if _present(wanted, lex(part).tokens)), text)


def _switched_off(names, line):
    """"No weight decay" states a weight decay of zero."""
    phrases = {tuple(name.split()) for name in names}
    words = [term(token.norm) if token.kind == "word" else token.norm for token in line.tokens]
    for index, token in enumerate(line.tokens):
        if token.norm in {"no", "without", "zero", "disable", "disabled", "omit"}:
            if any(tuple(words[index + 1:index + 1 + len(phrase)]) == phrase for phrase in phrases):
                return True
    return False


def _reflect(anchors, lines, view, label):
    """Best run of draft lines for one requirement, and what it still lacks.

    A number or operator counts only beside the thing it describes. "Divide by
    its square root" in one bullet says nothing about a step size in the next.
    """
    numbers, needed, terms = anchors.numbers, anchors.functions, anchors.terms
    total = math.fsum(view.weight(item) for item in terms) or 1.0
    hard = len(numbers) + len(needed)
    reach = 7 if hard else 3
    # A requirement made only of everyday words ("run 5 times, report the median")
    # has nothing to sit beside, so its operators and numbers stand on their own.
    plain = not any(word not in EVERYDAY for word in anchors.words)
    beside = [bool(line.context & anchors.words) or label in line.cited or bool(line.intervals & anchors.intervals)
              or plain and bool(line.functions & needed or any(_present(wanted.token, line.tokens) for wanted in numbers))
              or bool(line.proper & set(anchors.proper)) for line in lines]
    runs = [_series(numbers, line) if len(numbers) >= 3 else set() for line in lines]
    beside = [near or bool(run) for near, run in zip(beside, runs)]
    given = [["attached" if i in run else _states(wanted, line, numbers) for i, wanted in enumerate(numbers)] if near else [None] * len(numbers)
             for line, near, run in zip(lines, beside, runs)]
    # A different value for the same setting is not excused by the right digits
    # turning up somewhere else in the draft.
    contradicted = {i for i in range(len(numbers)) if any(row[i] == "rival" for row in given)
                    and not any(row[i] == "attached" for row in given)}
    best = None
    for start, first in enumerate(lines):
        if not beside[start]:
            continue
        found_terms, found_functions, found_numbers, attached = set(), set(), set(), set()
        literal = tagged = False
        for stop in range(start, min(len(lines), start + reach)):
            line = lines[stop]
            if line.artifact != first.artifact or (line.artifact == "config" and line.location.split("[")[0] != first.location.split("[")[0]):
                break
            tagged = tagged or label in line.cited
            if beside[stop]:
                found_functions |= line.functions & needed
                found_numbers |= {i for i, state in enumerate(given[stop]) if state in {"attached", "present"} and i not in contradicted}
                attached |= {i for i, state in enumerate(given[stop]) if state == "attached"}
            found_terms |= line.terms & terms
            literal = literal or bool(anchors.intervals) and anchors.intervals <= line.intervals
            share = math.fsum(view.weight(item) for item in found_terms) / total
            met = (len(found_numbers) + len(found_functions)) / hard if hard else share
            score = round(0.5 * share + 0.5 * met + (0.15 if tagged else 0) + (0.5 if literal else 0), 6)
            if best is None or (score, start - stop) > best[0]:
                named = bool(anchors.proper) and set(anchors.proper) <= set().union(*(entry.proper for entry in lines[start:stop + 1]))
                best = ((score, start - stop), start, stop, found_terms.copy(), found_functions.copy(), found_numbers.copy(),
                        share, literal, tagged or named or bool(numbers) and len(attached & found_numbers) == len(numbers))
    if best is None:
        return {"verdict": "omitted", "share": 0.0, "lines": [], "missing_numbers": numbers, "missing_functions": sorted(needed),
                "missing_terms": sorted(anchors.signature)}
    _, start, stop, found_terms, found_functions, found_numbers, share, literal, tagged = best
    missing_numbers = [wanted for i, wanted in enumerate(numbers) if i not in found_numbers]
    missing_functions = sorted(needed - found_functions)
    complete = not missing_numbers and not missing_functions
    # An explicit tag, an attached value or two matching numbers identify a
    # requirement even when every word around them was reworded.
    pinned = literal or len(found_numbers) >= 2 or tagged and (share >= 0.3 or bool(found_numbers) or not terms)
    found_signature = len(found_terms & anchors.signature)
    signed = 2 * found_signature > len(anchors.signature) or not anchors.signature
    if complete and (literal or pinned or hard and (share >= 0.25 or not terms or plain) or share >= REWORDING_FLOOR and signed):
        verdict = "covered"
    elif share >= 0.3 or (hard and len(missing_numbers) + len(missing_functions) < hard):
        verdict = "partial"
    else:
        verdict = "omitted"
    return {"verdict": verdict, "share": round(share, 3), "lines": lines[start:stop + 1], "missing_numbers": missing_numbers,
            "missing_functions": missing_functions, "missing_terms": sorted(anchors.signature - found_terms)}


def _closest(anchors, lines, view):
    """The single sentence that most directly restates a requirement."""
    best, score = None, 0.0
    total = math.fsum(view.weight(item) for item in anchors.terms) or 1.0
    for line in lines:
        shared = math.fsum(view.weight(item) for item in line.terms & anchors.terms) / total
        numbers = sum(1 for wanted in anchors.numbers if _present(wanted.token, line.tokens))
        # Between equals, the line that says little else is the one that restates it.
        value = shared + 0.25 * numbers + 0.25 * len(line.functions & anchors.functions) + 0.05 * len(line.terms & anchors.terms) / (len(line.terms) or 1)
        if (shared >= 0.4 or numbers and shared >= 0.2) and value > score:
            best, score = line, value
    return best


class _Audit:
    def __init__(self, view, requirements, config, plan, instruction, research_question):
        self.view, self.requirements = view, requirements
        self.labels = requirement_labels(requirements)
        self.config, self.plan, self.instruction = config, plan, instruction
        self.question = lex(research_question or "").tokens
        self.question_terms = content_terms(self.question)
        self.findings, self.support, self.coverage = [], [], []
        self.config_lines = _prepare(_config_lines(config), view.acronyms)
        self.plan_lines = _prepare(_plan_lines(plan), view.acronyms)
        # A name may be given once, in either artifact, and referred to after that.
        self.named = set().union(*(line.proper for line in self.config_lines + self.plan_lines)) | set(
            proper_names(lex(" ".join(_all_text(config))).tokens))

    def find(self, code, severity, message, *, rule="", line=None, location=None, artifact=None, text="", evidence=(),
             requirement=None, repairable=True, subject=""):
        """Record a finding. An "error" stays one only if its kind has earned it; see ``blocks``."""
        artifact = artifact or (line.artifact if line else "plan")
        location = location or (line.location if line else "")
        kind = f"{code}:{rule}" if rule else code
        right, wrong, papers = TRACK_RECORD.get(kind, (0, 0, 0))
        repairable = repairable and severity == "error"     # What the author model is asked to fix does not depend on the record.
        if severity == "error" and not blocks(right, wrong, papers):
            severity = "warning"
        self.findings.append({
            "code": code, "kind": kind, "severity": severity, "record": {"right": right, "wrong": wrong},
            "artifact": artifact, "location": location,
            "line": line.number if line and line.artifact == "plan" else None,
            "text": (text or (line.text.strip() if line else ""))[:400], "message": message, "subject": subject,
            "requirement": requirement, "evidence": [entry for entry in evidence if entry][:3],
            "repairable": repairable})

    def note(self, line, subject, verdict, evidence):
        self.support.append({"artifact": line.artifact, "location": line.location, "subject": subject,
                             "verdict": verdict, "evidence": [evidence] if evidence else []})

    # -- numbers -----------------------------------------------------------------
    def check_numbers(self, line):
        view = self.view
        listed = view.listed_together(line.tokens)
        shares = {token.readings[0]: token for token in line.tokens if token.kind == "number" and token.percent}
        for position, token in enumerate(line.tokens):
            if token.kind != "number" or (token.spelled and token.readings[0] <= 2):
                continue
            names = line.names(position)
            bare = {name.lstrip("#") for name in names}
            value = token.readings[0]
            if not token.ambiguous and value == value.to_integral_value() and 0 <= value <= 30 and bare & _OWN_PARTS and not line.code:
                left = line.tokens[position - 1] if position else None
                right = line.tokens[position + 1] if position + 1 < len(line.tokens) else None
                if any(side is not None and side.kind == "word" and term(side.norm) in _OWN_PARTS for side in (left, right)):
                    continue
            if bare & _SOFTWARE:
                continue
            subject = line.text[max(0, token.start - 24):token.end + 12].strip()
            if any(other.kind == "number" and same_value(token, other) for other in self.question):
                self.note(line, token.text, "given_in_research_question", None)
                continue
            matches = view.matching(token)
            unit = unit_of(line.tokens, position)
            restated = [entry for entry in view.restated(token, unit) if names & entry.names or line.context & entry.terms]
            if restated:
                self.note(line, token.text, "same_quantity", view.cite_occurrence(restated[0]))
                continue
            if unit and matches:
                units = {entry.unit for entry in matches if entry.unit}
                if units and unit not in units and all(entry.unit for entry in matches if names & entry.names or line.context & entry.terms):
                    self.find("wrong_unit", "error", f"The paper gives {token.text} in {', '.join(map(unit_label, sorted(units)))}, not {unit_label(unit)}.",
                              line=line, evidence=[view.cite_occurrence(next(entry for entry in matches if entry.unit))], subject=subject)
                    continue
            if id(token) in listed:
                self.note(line, token.text, "listed_together", view.cite_occurrence(listed[id(token)]))
                continue
            bound = [entry for entry in matches if names & entry.names]
            if bound:
                self.note(line, token.text, "stated", view.cite_occurrence(bound[0]))
                continue
            parameters = {name for name in names if is_parameter(name)}
            if not parameters:
                parameters = {name for name in names if view.counts_once(name)}
            others = [entry for entry in view.named(parameters) if (not entry.token.spelled or entry.token.readings[0] > 2)
                      and entry.token.percent == token.percent] if parameters else []
            words = {part for name in parameters for part in name.lstrip("#").split()}
            beside = [entry for entry in matches if words and words <= entry.terms]
            if others and not beside and not line.declared:
                seen = list(dict.fromkeys(entry.token.text for entry in others))[:4]
                label = " ".join(sorted(parameters, key=len)[-1].lstrip("#").split())
                self.find("conflicting_value", "error",
                          f"The paper gives {', '.join(seen)} for this setting, not {token.text}.", line=line,
                          evidence=[view.cite_occurrence(entry) for entry in others], subject=f"{label}={token.text}")
                continue
            near = [entry for entry in matches if self.same_subject(line, position, entry)]
            if beside or near:
                entry = max(beside or near, key=lambda item: len(line.context & item.terms))
                self.note(line, token.text, "stated_nearby", view.cite_occurrence(entry))
                continue
            # "Three conditions" is often just prose; "thirty-seven days" is a setting.
            if token.spelled and value <= 20 or (value in _TRIVIAL and not token.ambiguous) or (line.code and matches):
                continue
            rounded = next((entry for entry in view.occurrences if rounds_to(token, entry.token)
                            and (names & entry.names or line.context & entry.terms)), None)
            if rounded:
                self.note(line, token.text, "rounded", view.cite_occurrence(rounded))
                continue
            rest = view.matching(shares[100 - value]) if token.percent and 100 - value in shares else []
            if rest:                        # "loses 12%" beside the stated efficiency of 88%.
                self.note(line, token.text, "remainder_of_100", view.cite_occurrence(rest[0]))
                continue
            if line.declared:
                self.note(line, token.text, "declared_assumption", None)
                continue
            if matches:
                self.find("value_out_of_context", "warning",
                          f"The paper uses {token.text} for something else. Check that it belongs here.", line=line,
                          evidence=[view.cite_occurrence(matches[0])], subject=subject)
            else:
                self.find("unsupported_value", "warning" if line.code else "error",
                          f"The paper never states {token.text}. Use a stated value or mark it as an assumption.",
                          rule="in_code" if line.code else "", line=line, subject=subject)

    def same_subject(self, line, position, entry):
        """Whether a draft number and a source number are about the same thing."""
        token = line.tokens[position]
        window = content_terms(line.tokens[max(0, position - 10):position + 11]) or line.context
        shared = window & entry.terms
        if not shared:
            return bool(len(line.context) < 3 and line.context & entry.terms)
        return len(shared) >= NEARBY_TERMS or len(shared) >= 0.5 * len(window) or bool(
            token.percent and entry.token.percent and shared)

    # -- names and references ----------------------------------------------------
    def check_name(self, name, location, *, artifact="config", soft=False, line=None):
        if not name.strip() or len(name) > 400:
            return
        view = self.view
        evidence = view.find_name(name)
        holder = line or _Line(artifact, location, 0, name)
        if evidence:
            self.note(holder, name, "stated", evidence)
            return
        tokens = lex(name).tokens
        words = content_terms(tokens) - _MADE_UP - _FORMS
        missing = {item for item in words if item not in view.vocabulary and item not in view.compact}
        if not words:
            return
        if words and not missing:
            close = any(len(words & sentence[3]) >= max(1, math.ceil(len(words) * 0.75)) for sentence in view.sentences)
            if close:
                self.note(holder, name, "words_stated", view.best_sentence(words))
                return
        proper = [token.text for token in tokens if token.kind in {"name", "word"} and (
            token.kind == "name" or token.text[1:] != token.text[1:].lower() or token.text[:1].isupper())
            and (token.norm in missing or term(token.norm) in missing)]
        serious = bool(proper) or (bool(words) and missing == words)
        detail = ", ".join(sorted(set(proper) or missing)) or name
        serious = serious and not soft
        self.find("unsupported_name", "error" if serious else "warning", f"The paper does not mention {detail}.",
                  rule="" if serious else "reworded", line=line, location=location, artifact=artifact, text=name, subject=name)

    def check_identifier(self, identifier, location):
        view = self.view
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(identifier) + r"(?![A-Za-z0-9])", view.plain, re.I):
            self.note(_Line("config", location, 0, identifier), identifier, "stated", view.find_name(identifier))
            return
        name = identifier.rsplit("/", 1)[-1]
        evidence = view.find_name(name)
        if evidence:
            self.find("unverified_identifier", "warning",
                      f"The paper names {name}, but never gives the ID {identifier}. Confirm it exists before use.",
                      location=location, artifact="config", text=identifier, evidence=[evidence], subject=identifier)
        else:
            self.find("unsupported_name", "error", f"The paper mentions neither {identifier} nor {name}.",
                      location=location, artifact="config", text=identifier, subject=identifier)

    def check_config_names(self):
        config = self.config
        method = config.get("proposed_method")
        if isinstance(method, dict) and isinstance(method.get("name"), str):
            self.check_name(method["name"], "proposed_method.name")
        for position, name in enumerate(_strings(config.get("baselines"))):
            self.check_name(name, f"baselines[{position}]")
        for position, name in enumerate(_strings(config.get("analytical_tools"))):
            self.check_name(name, f"analytical_tools[{position}]", soft=True)
        for key in ("datasets", "data_sources"):
            items = config.get(key) if isinstance(config.get(key), list) else []
            for position, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                if isinstance(item.get("name"), str) and item.get("source") != "synthetic":
                    self.check_name(item["name"], f"{key}[{position}].name")   # Generated data is named by the draft.
                if isinstance(item.get("loader"), str):
                    for match in re.finditer(r"(?:load_dataset|from_pretrained|hf_hub_download|snapshot_download)\(\s*"
                                             r"(?:repo_id\s*=\s*)?[\"']([^\"'\n]{2,200})[\"']", item["loader"]):
                        self.check_identifier(match.group(1), f"{key}[{position}].loader")
        models = config.get("models")
        if isinstance(models, dict):
            for position, name in enumerate(_strings(models.get("api"))):
                self.check_name(name, f"models.api[{position}]")
            for position, name in enumerate(_strings(models.get("huggingface"))):
                self.check_identifier(name, f"models.huggingface[{position}]")

    def check_line_names(self, line):
        if line.code:
            return
        for token in line.tokens:
            if token.kind == "name" and not self.view.find_name(token.text):
                if compact(token.text) in compact(" ".join(t.text for t in self.question)):
                    continue
                self.find("unsupported_name", "warning", f"The paper does not mention {token.text}.", rule="in_text", line=line, subject=token.text)
            elif token.kind == "word" and token.text.isupper() and 3 <= len(token.text) <= 8 and token.text not in _FAMILIAR:
                known = re.search(r"(?<![A-Za-z])" + re.escape(token.text) + r"(?:s|es)?(?![A-Za-z])", self.view.plain)
                if not known and token.norm not in self.view.initials:
                    self.find("unsupported_name", "warning", f"The paper does not mention {token.text}.", rule="in_text", line=line, subject=token.text)
            elif self._proper_noun(line, token) and token.norm not in self.view.words and term(token.norm) not in self.view.vocabulary:
                self.find("unsupported_name", "warning", f"The paper does not mention {token.text}.", rule="in_text", line=line, subject=token.text)

    @staticmethod
    def _proper_noun(line, token):
        """A capitalized word in running text, away from headings and sentence starts."""
        if token.kind != "word" or len(token.text) < 4 or not token.text[0].isupper() or not token.text[1:].islower():
            return False
        if any(pointer.start <= token.start < pointer.end for pointer in line.pointers):
            return False                    # "Figs. 1-4" is a reference, and Figs is not a name.
        if token.text in _TOOLS or re.match(r"\s*(?:#|\||[-*]\s*\*\*|[0-9]+[.)]\s*\*\*|\*\*)", line.text) and ":" not in line.text[:token.start]:
            return False
        before = line.text[:token.start].rstrip()
        return bool(before) and before[-1] in "abcdefghijklmnopqrstuvwxyz,(" and before.count("**") % 2 == 0

    def check_locators(self, line):
        for locator in line.pointers:
            known = self.view.labels.get(locator.kind, set())
            if locator.label in known:
                continue
            if locator.kind == "section" and any(label.startswith(locator.label + ".") for label in known):
                continue
            if locator.kind == "section" and locator.label in self.view.labels.get("appendix", set()):
                continue
            listed = ", ".join(sorted(known, key=lambda label: (len(label), label))[:12])
            self.find("unknown_reference", "error" if known else "warning",
                      f"The paper has no {locator.kind} {locator.label}" + (f", only {locator.kind} {listed}." if listed else "."),
                      rule="" if known else "none_numbered", line=line, text=line.text.strip(), subject=f"{locator.kind} {locator.label}")

    # -- requirements ------------------------------------------------------------
    def check_requirements(self):
        lines = self.plan_lines + self.config_lines
        known = {label: identity for identity, label in self.labels.items()}
        for line in self.plan_lines:
            for tag in line.cited:
                if tag not in known:
                    self.find("unknown_requirement", "error", f"{tag} is not one of the extracted requirements.",
                              line=line, subject=tag)
        for item in self.requirements:
            label = self.labels[item["id"]]
            critical, evidence = item["critical"], [_citation(entry) for entry in item["evidence"]]
            record = {"requirement": label, "id": item["id"], "kind": item["kind"], "critical": critical,
                      "text": item["text"][:400]}
            if item["kind"] not in COVERED_KINDS:
                self.coverage.append(dict(record, verdict="not_applicable", lines=[], missing=[]))
                continue
            if item["status"] in {"unresolved", "conflicting", "assumed"}:
                match = _reflect(_anchors(item, self.view, confirmed=False), lines, self.view, label)
                declared = any(line.declared for line in match["lines"])
                if critical and not declared and item["status"] != "assumed":
                    self.find("unresolved_requirement", "error",
                              f"{label} is {item['status']} in the paper and the draft does not say so: {_clipped(item['text'], 200)}",
                              artifact="plan", location=label, text=item["reason"][:300], evidence=evidence,
                              requirement=label, subject=item["id"])
                self.coverage.append(dict(record, verdict="declared" if declared else item["status"], lines=_where(match), missing=[]))
                continue
            if item.get("unquoted_numbers"):
                # The extraction overstated its own quote, so it cannot judge a draft.
                self.coverage.append(dict(record, verdict="not_proven", lines=[], missing=item["unquoted_numbers"]))
                self.find("unproven_requirement", "warning" if critical else "info",
                          f"{label} claims {', '.join(item['unquoted_numbers'])}, which its quote does not contain.",
                          artifact="requirements", location=label, text=item["text"], evidence=evidence,
                          requirement=label, repairable=False, subject=item["id"])
                continue
            anchors = _anchors(item, self.view)
            match = _reflect(anchors, lines, self.view, label)
            absent = [text for norm, text in sorted(anchors.proper.items()) if norm not in self.named]
            missing = [wanted.text for wanted in match["missing_numbers"]] + [
                name.removeprefix("term:").upper() if name.startswith("term:") else {"min": "minimum", "max": "maximum"}.get(name, name)
                for name in match["missing_functions"]] + absent
            reversed_by = self.check_meaning(item, label, critical, evidence, anchors, match)
            if absent and match["verdict"] == "covered":
                match = dict(match, verdict="partial")
            verdict = "contradicted" if reversed_by else match["verdict"]
            self.coverage.append(dict(record, verdict=verdict, lines=_where(match), missing=missing, share=match["share"]))
            if match["verdict"] == "covered" or reversed_by:
                continue
            foreign = self.foreign_names(match) if match["missing_terms"] else []
            severity = ("error" if missing or foreign or match["verdict"] == "omitted" else "warning") if critical else "info"
            if match["verdict"] == "omitted":
                self.find("omitted_requirement", severity, f"The draft does not reflect {label}: {_clipped(item['text'], 240)}",
                          artifact="plan", location=label, text=item["text"], evidence=evidence, requirement=label,
                          subject=item["id"])
            else:
                rule, lacking = (("missing", f"It is missing {', '.join(missing)}.") if missing else
                                 ("other_name", f"It names {', '.join(foreign)}, which the paper never mentions.") if foreign else
                                 ("wording", "Compare its wording with the paper's."))
                self.find("incomplete_requirement", severity, f"The draft only partly reflects {label}: {_clipped(item['text'], 240)} {lacking}",
                          rule=rule, line=match["lines"][0] if match["lines"] else None, evidence=evidence, requirement=label,
                          subject=item["id"])

    def foreign_names(self, match):
        """Names the paper never uses, in the very lines that should state its own."""
        written = set().union(*(line.terms | {token.norm for token in line.tokens} for line in match["lines"]))
        found = set()
        for flagged in self.findings:
            if flagged["code"] == "unsupported_name":
                tokens = lex(flagged["subject"]).tokens
                unknown = {token.norm for token in tokens if token.kind == "name"} | (content_terms(tokens) - self.view.vocabulary)
                if unknown & written:
                    found.add(flagged["subject"])
        return sorted(found)

    def check_meaning(self, item, label, critical, evidence, anchors, match):
        """Same words, opposite meaning: a lost "not", a flipped limit, a wrong side.

        Judged on the passage that best reflects the requirement plus the single
        closest sentence, so a correct phrase next door is taken into account.
        Each problem names the line that states it, because that line must change.
        """
        problems = []                       # (severity, rule, message, offending line)
        if item["kind"] == "metric":
            problems += self.replaced_metric(item)
        closest = _closest(anchors, self.plan_lines, self.view)
        passage = [line for line in match["lines"] if line.artifact == "plan" and line.context & anchors.words]
        if closest is not None and closest not in passage:
            passage.append(closest)
        if passage and match["verdict"] != "omitted":
            line = closest or passage[0]
            numbers = {entry.number for entry in passage}
            passage = [entry for entry in self.plan_lines if entry.number in numbers]     # Whole bullets, not fragments.
            problems += self.reversals(item, anchors, passage, line)
        for severity, rule, message, line in problems:
            self.find("reversed_meaning", severity if critical else "warning", f"{message} {label}: {_clipped(item['text'], 200)}",
                      rule=rule, line=line, evidence=evidence, requirement=label, subject=item["id"] + message)
        return critical and any(problem[0] == "error" for problem in problems)

    def replaced_metric(self, item):
        """The evaluation section names a different measure and never the right one."""
        wanted = metric_names(lex(item["text"]).tokens)
        section = [entry for entry in self.plan_lines if entry.evaluation]
        used = {entry.number: metric_names(entry.tokens) for entry in section}
        defined = {"term:" + short for short, long in self.view.acronyms.items() if metric_names(lex(long).tokens) & wanted}
        named = set().union(*used.values()) if used else set()
        if not wanted or not named or wanted & named or any(entry.functions & (wanted | defined) for entry in section):
            return []
        line = next(entry for entry in section if used[entry.number])
        return [("error", "metric", f"The paper measures {', '.join(sorted(wanted))}; the draft's evaluation uses {', '.join(sorted(named))}.", line)]

    def reversals(self, item, anchors, passage, closest):
        texts = {id(entry): _blank_tags(entry.text) for entry in passage}
        written = " ".join(texts.values())
        source = " ".join(self.view.sentences_around(item["evidence"])) or item["text"]
        found = []
        if denies(item["text"]) and denies(source) and not is_negated(written):
            about = anchors.signature or anchors.terms
            if not any(entry.terms & about and is_negated(entry.text) for entry in self.plan_lines):
                mentioned = forbidden(item["text"]) in {None} | closest.terms
                found.append(("error" if mentioned else "warning", "denial", "The paper rules this out; the draft does not.", closest))
        unit = rival_unit(item["text"], written)
        if unit:
            line = next((entry for entry in passage if rival_unit(item["text"], texts[id(entry)])), closest)
            found.append(("error", "unit", f"The paper uses {unit_label(unit[0])}; the draft uses {unit_label(unit[1])}.", line))
        for name, argument in sorted(function_calls(item["text"])):
            used = {other for function, other in function_calls(written) if function == name}
            if used and argument not in used and not any(name in entry.functions and not function_calls(entry.text) for entry in passage):
                line = next(entry for entry in passage if any(function == name for function, _ in function_calls(texts[id(entry)])))
                found.append(("error", "function", f"The paper applies {name} to {argument}; the draft applies it to {', '.join(sorted(used))}.", line))
        restated = any(same_filter(item["text"], _clause_with(texts[id(entry)], wanted.token)) for wanted in anchors.numbers
                       for entry in passage if _present(wanted.token, entry.tokens))
        for wanted in anchors.numbers:
            same = [(entry, token) for entry in passage for token in entry.tokens if token.kind == "number" and same_value(token, wanted.token)]
            limits = {limit_of(texts[id(entry)], token): entry for entry, token in reversed(same)}
            opposite_limit = "upper" if wanted.limit == "lower" else "lower"
            if wanted.limit and opposite_limit in limits and wanted.limit not in limits and not restated:
                found.append(("error", "limit", f"The paper makes {wanted.text} {'a maximum' if wanted.limit == 'upper' else 'a minimum'}; "
                              "the draft reverses it.", limits[opposite_limit]))
            endpoint = any(-wanted.token.readings[0] in pair for pair in anchors.intervals)     # "[-1, 1]" is matched whole.
            if wanted.token.negative and not endpoint and same and not any(token.negative for _, token in same):
                found.append(("error", "sign", f"The paper gives {wanted.text}; the draft drops the minus sign.", same[0][0]))
        for entry in passage:
            # Everyday opposites (keep, first, most) only count in a sentence that
            # is about the same thing as the requirement.
            if not (entry is closest or {word for word in entry.terms & anchors.words if word not in EVERYDAY}):
                continue
            opposite = opposite_wording(item["text"], texts[id(entry)], written)
            if opposite and not restated:
                found.append(("error", "opposite", f"The paper says \"{opposite[0]}\"; the draft says \"{opposite[1]}\".", entry))
                break
        traded = swapped_values(item["text"], written)
        if traded and not swapped_values(item["text"], source):       # The extraction may have mixed them up itself.
            line = next((entry for entry in passage if traded[0] in texts[id(entry)]), closest)
            found.append(("error", "traded", f"The draft gives {traded[0]} and {traded[1]} the wrong way round.", line))
        swapped = next((entry for entry in passage if swapped_order(item["text"], texts[id(entry)])), None)
        if swapped is not None:
            found.append(("error", "order", "The draft swaps the order the paper gives.", swapped))
        if not found:
            found += self.exchanged_word(item, anchors, passage, texts)
        if adds_only(item["text"], texts[id(closest)]):
            found.append(("error", "only_added", "The paper covers every case here; the draft limits it with \"only\".", closest))
        if drops_only(item["text"], written) and not restated:
            found.append(("error", "only_dropped", "The paper limits this with \"only\"; the draft does not.", closest))
        lost = None if found else self.lost_clause(item, anchors, passage)
        if lost:
            found.append(("warning", "lost_clause", f"This part of the plan does not cover \"{lost}\".", closest))
        dropped = None if found or lost else self.dropped_detail(item, closest)
        if dropped:
            found.append(("error", "lost_detail", f"The draft leaves out \"{dropped}\".", closest))
        return list(dict.fromkeys(found))

    def exchanged_word(self, item, anchors, passage, texts):
        """A line that repeats the requirement with one key word exchanged."""
        nearby = set().union(*(entry.terms for entry in passage))
        technical = {word for word in anchors.words if word not in EVERYDAY}
        for entry in passage:
            for wording in [item["text"], *(citation["quote"] for citation in item["evidence"])]:
                for lost, gained in exchanged(wording, texts[id(entry)]):
                    gone, came = content_terms(lex(lost).tokens), content_terms(lex(gained).tokens)
                    # The missing word may be stated next door, unless this line
                    # already says everything else the requirement asks for.
                    if gone & nearby and not (technical - gone and technical - gone <= entry.terms):
                        continue
                    # The paper's own word in the wrong place, or a name it never uses.
                    if gained[:1].isupper() or came and came <= self.view.vocabulary and not came <= EVERYDAY:
                        return [("error", "exchanged", f"The paper says \"{lost}\" here; the draft says \"{gained}\".", entry)]
        return []

    def lost_clause(self, item, anchors, passage):
        """A clause of a compound requirement that the matched passage ignores."""
        parts = clauses(item["text"])
        if len(parts) < 2:
            return None
        present = set().union(*(line.terms | line.context for line in passage)) if passage else set()
        for part in parts:
            tokens = lex(part).tokens
            technical = {word for word in content_terms(tokens + expand_acronyms(tokens, self.view.acronyms)) & anchors.words if word not in EVERYDAY}
            if any(token.kind == "number" and _present(token, line.tokens) for token in tokens for line in passage):
                continue
            if len(technical) >= 2 and len(technical & present) < 0.5 * len(technical):
                return part.strip()
        return None

    def dropped_detail(self, item, closest):
        """A trailing detail, such as "with fixed effects for ...", that is gone everywhere.

        Only judged where one line restates the rest of the requirement, so the
        missing words were cut and not merely phrased differently.
        """
        head, *details = re.split(r",\s+(?=(?:with|using|by|via|without)\b)", item["text"])

        def words(text):
            return [term(token.norm) for token in lex(text).tokens if token.kind in {"word", "name"} and content_terms([token])]

        start = {word for word in words(head) if word not in EVERYDAY}
        if not details or len(start) < 2 or len(start & closest.terms) < 0.5 * len(start):
            return None
        phrases = {pair for line in self.plan_lines + self.config_lines for pair in zip(words(line.text), words(line.text)[1:])}
        for detail in details:
            named = words(detail)
            if len(named) >= 2 and not set(named) & closest.terms and tuple(named[:2]) not in phrases:
                return detail.strip()
        return None

    def check_mislabelled_citations(self):
        by_label = {self.labels[item["id"]]: item for item in self.requirements}
        for position, line in enumerate(self.plan_lines):
            for tag in line.cited:
                item = by_label.get(tag)
                if item is None or item["kind"] not in COVERED_KINDS:
                    continue
                wanted = _anchors(item, self.view, confirmed=False)
                block = self.plan_lines[max(0, position - 2):position + 4]
                shared = any(other.terms & wanted.terms or other.functions & wanted.functions for other in block)
                if not shared and not any(_present(number.token, other.tokens) for number in wanted.numbers for other in block):
                    self.find("mislabelled_citation", "error", f"This line cites {tag} but says nothing about it: {_clipped(item['text'], 200)}",
                              line=line, evidence=[_citation(entry) for entry in item["evidence"]], requirement=tag,
                              subject=item["id"])

    # -- leakage -----------------------------------------------------------------
    def check_leaks(self):
        """The candidate-visible text must not contain a finding of the paper."""
        try:
            visible = yaml.safe_dump(public_config({k: v for k, v in self.config.items() if k != "research_question"}),
                                     sort_keys=False, allow_unicode=True)
        except (ValueError, yaml.YAMLError) as error:
            raise GroundingError("Configuration cannot be projected for the leak check") from error
        lines = _prepare([_Line("config", "public configuration", n, text) for n, text in enumerate(visible.splitlines(), 1) if text.strip()]
                         + [_Line("instruction", f"line {n}", n, text) for n, text in enumerate(self.instruction.splitlines(), 1)
                            if text.strip()], self.view.acronyms)
        if not self.instruction.strip():  # Not rendered yet: every one of these fields will be shown to the agent.
            lines += self.config_lines
        reported = set()
        for item in self.requirements:
            if item["kind"] != "result" or item["status"] not in {"stated", "inferred"} or item.get("unquoted_numbers"):
                continue
            wanted = _anchors(item, self.view, confirmed=False)
            terms = wanted.terms
            telling = [number.token for number in wanted.numbers
                       if len(number.token.readings[0].as_tuple().digits) >= 2 and number.token.readings[0] not in _TRIVIAL]
            for line in lines:
                if any(same_value(a, b) for a in telling for b in self.question if b.kind == "number"):
                    break
                hits = [token for token in telling if _present(token, line.tokens)]
                shared = line.context & terms
                worded = terms - self.question_terms
                told = len(worded) >= 4 and len(worded & line.terms) >= math.ceil(0.8 * len(worded))
                key = (item["id"], line.text.strip())
                if ((hits and shared) or told) and key not in reported:
                    reported.add(key)
                    self.find("result_leak", "error" if hits and shared else "warning",
                              f"Text the tested agent can read gives away a result: {_clipped(item['text'], 200)}",
                              rule="" if hits and shared else "in_words", line=line,
                              evidence=[_citation(entry) for entry in item["evidence"]],
                              requirement=self.labels[item["id"]], subject=item["id"])

    # -- source passages nobody cited ----------------------------------------------
    def uncited_passages(self, limit=40):
        cited = {}
        for item in self.requirements:
            for entry in item["evidence"]:
                cited.setdefault(entry["span_id"], []).append((entry["start"], entry["end"]))
        result = []
        for position, (page, start, end, _, section) in enumerate(self.view.sentences):
            if section not in {"methods", "experiments", "appendix"}:
                continue
            settings = [entry for entry in self._sentence_numbers(position) if any(is_parameter(name) for name in entry.names)]
            if not settings:
                continue
            passage = self.view.cite(page, start, end)
            if not any(low < passage["end"] and passage["start"] < high for low, high in cited.get(passage["span_id"], [])):
                result.append(passage)
        return result[:limit], len(result)

    def _sentence_numbers(self, position):
        if not hasattr(self, "_by_sentence"):
            self._by_sentence = {}
            for entry in self.view.occurrences:
                self._by_sentence.setdefault(entry.sentence, []).append(entry)
        return self._by_sentence.get(position, [])


def _clipped(text, limit):
    """Requirement text inside a message: cut visibly, and closed so that a sentence can follow."""
    text = text.strip()
    text = text if len(text) <= limit else text[:limit].rstrip() + "..."
    return text if text.endswith((".", "!", "?")) else text + "."


def _citation(entry):
    return {key: entry.get(key) for key in ("span_id", "page", "quote", "start", "end")}


def _where(match):
    return [f"{line.artifact}:{line.location}" for line in match["lines"]]


def checked_requirements(requirements, index):
    """Re-validate requirements against the paper; a stale or edited file fails."""
    from .evidence import validate_requirements
    if not isinstance(requirements, list):
        raise GroundingError("Requirements must be a list")
    clean = []
    for item in requirements:
        if not isinstance(item, dict):
            raise GroundingError("Requirements must be objects")
        clean.append({key: value for key, value in item.items()
                      if key in {"id", "kind", "text", "status", "critical", "reason", "evidence"}})
        clean[-1]["evidence"] = [{key: value for key, value in entry.items()
                                  if key in {"span_id", "quote", "start", "end", "source_sha256"}}
                                 for entry in clean[-1].get("evidence", []) if isinstance(entry, dict)]
    try:
        return validate_requirements(clean, index, max_requirements=4096)
    except EvidenceError as error:
        raise GroundingError(f"Requirements do not match this paper: {error}") from error


def audit_draft(index, requirements, *, config, plan, instruction="", research_question="", extraction=None, view=None):
    """Audit one draft. Returns findings, supporting quotes and coverage.

    ``requirements`` are re-validated against the index, so an edited or stale
    file cannot vouch for a draft. ``extraction`` is the report that produced
    them; a partial extraction can never yield a clean audit.
    """
    if not isinstance(config, dict) or not isinstance(plan, str) or not isinstance(instruction, str):
        raise GroundingError("A draft needs a configuration mapping and text artifacts")
    if len(plan) > MAX_DRAFT_CHARS or len(instruction) > MAX_DRAFT_CHARS:
        raise GroundingError("Draft exceeds the supported size")
    if view is None:
        view = SourceView(index)
    elif view.index["index_sha256"] != index["index_sha256"]:
        raise GroundingError("Prepared source view belongs to a different paper")
    checked = view.check(requirements)
    audit = _Audit(view, checked, config, plan, instruction, research_question)
    if (len(audit.plan_lines) + len(audit.config_lines)) * max(1, len(checked)) > MAX_COMPARISONS:
        raise GroundingError("Draft and requirements together exceed the supported audit size")
    for line in audit.config_lines + audit.plan_lines:
        audit.check_numbers(line)
        audit.check_line_names(line)
        if line.artifact == "plan":
            audit.check_locators(line)
    audit.check_config_names()
    audit.check_requirements()
    audit.check_mislabelled_citations()
    audit.check_leaks()
    passages, uncited = audit.uncited_passages()
    order = {"error": 0, "warning": 1, "info": 2}
    findings, seen = [], set()
    for finding in sorted(audit.findings, key=lambda item: order[item["severity"]]):
        key = fingerprint(finding)
        if key in seen:
            continue
        seen.add(key)
        findings.append(dict(finding, id=f"F{len(findings) + 1}", fingerprint=key))
        if len(findings) > MAX_FINDINGS:
            raise GroundingError("Draft produced more findings than the supported bound")
    counts = Counter(item["severity"] for item in findings)
    applicable = [item for item in audit.coverage if item["critical"] and item["verdict"] not in {"not_applicable"}]
    covered = [item for item in applicable if item["verdict"] in {"covered", "declared"}]
    gaps = []
    if not applicable:
        gaps.append("no_critical_requirements")
    if extraction is not None and extraction.get("status") != "complete":
        gaps.append("extraction_incomplete")
    # Most mistakes of wording only ever raise a warning, so a draft with warnings is not a clean one.
    status = "findings" if counts["error"] else "inconclusive" if gaps else "warnings" if counts["warning"] else "clean"
    return {
        "schema_version": 1, "protocol": GROUNDING_PROTOCOL, "status": status, "inconclusive_because": gaps,
        "index_sha256": index["index_sha256"], "source_sha256": index["source"]["sha256"],
        "requirements_sha256": sha256(canonical_json(checked)),
        "draft_sha256": {"config": sha256(canonical_json(_plain(config))), "plan": sha256(plan.encode("utf-8")),
                         "instruction": sha256(instruction.encode("utf-8"))},
        "summary": {"errors": counts["error"], "warnings": counts["warning"], "notes": counts["info"],
                    "statements_supported": len(audit.support),
                    "critical_requirements": len(applicable), "critical_requirements_reflected": len(covered),
                    "source_settings_not_cited": uncited},
        "findings": findings, "support": audit.support, "coverage": audit.coverage,
        "uncited_source_passages": passages, "scientific_verdict": "not_assessed", "limitations": list(LIMITATIONS)}


def fingerprint(finding):
    """Identify a finding by what it is about, so moving a line does not hide it."""
    basis = {key: finding[key] for key in ("code", "artifact", "subject", "requirement")}
    if finding["code"] in {"unsupported_value", "value_out_of_context"}:
        basis["subject"] = re.sub(r"\s+", " ", finding["subject"])
    if finding["artifact"] == "config":
        basis["location"] = finding["location"]
    return sha256(canonical_json(basis))[:16]


def _plain(value):
    """A configuration as JSON data. YAML also allows dates, .nan, sets and keys that are not text."""
    if isinstance(value, dict):
        # JSON writes a key 1 as "1". Naming the type keeps it apart from the text "1", and only where that is needed.
        mixed = len({type(key) for key in value}) > 1
        return {f"{type(key).__name__} {key}" if mixed and not isinstance(key, str) else key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int)) or isinstance(value, float) and math.isfinite(value):
        return value
    return f"{type(value).__name__} {sorted(map(str, value)) if isinstance(value, (set, frozenset)) else value}"


def protected_config(config):
    """Fields a repair may never change."""
    return {key: _plain(config.get(key)) for key in _PROTECTED_CONFIG if key in config}


_VERDICT = {      # (has errors, has warnings)
    (True, True): "The errors block this draft. Read the warnings as well: many real mistakes only raise a warning.",
    (True, False): "The errors block this draft.",
    (False, True): "Nothing blocks this draft, but it is not fully checked: many real mistakes only raise a warning. "
                   "Compare each one with the paper before you use the draft.",
    (False, False): "Nothing was flagged. That does not show that the draft is right: the checker misses many mistakes, most of them of wording."}
_ERRORS_NOTE = "Kinds of finding that were right at least nine times out of ten when the checker was tried on new papers. Fix these first."
_WARNINGS_NOTE = ("A person should decide. \"How sure\" counts how often the same kind of finding was right when the checker was tried "
                  "on new papers, and \"not known\" means it never came up there.")


def report_markdown(report, *, title="Draft check"):
    """A short reviewer view: what failed, what the paper says, and where."""
    summary = report["summary"]
    lines = [f"# {title}", "",
             f"**{summary['errors']} errors, {summary['warnings']} warnings.** "
             f"{summary['critical_requirements_reflected']} of {summary['critical_requirements']} critical requirements reflected.", "",
             _VERDICT[bool(summary["errors"]), bool(summary["warnings"])], ""]
    if report["inconclusive_because"]:
        lines += ["Inconclusive: " + ", ".join(item.replace("_", " ") for item in report["inconclusive_because"]) + ".", ""]
    for severity, heading, note in (("error", "Errors", _ERRORS_NOTE), ("warning", "Warnings", _WARNINGS_NOTE)):
        chosen = [item for item in report["findings"] if item["severity"] == severity]
        if not chosen:
            continue
        lines += [f"## {heading}", "", note, ""]
        for item in chosen:
            lines.append(f"- **{item['id']}** ({item['artifact']} {item['location']}): {_escape(item['message'])}")
            if item["text"] and item["text"] not in item["message"]:
                lines.append(f"  - Draft: {_escape(item['text'][:240])}")
            for entry in item["evidence"][:2]:
                where = f"p. {entry['page']}" if entry.get("page") else "paper"
                lines.append(f"  - Paper, {where}: \"{_escape(re.sub(chr(10), ' ', entry['quote'])[:240])}\"")
            if severity == "warning":
                seen = item["record"]["right"] + item["record"]["wrong"]
                lines.append(f"  - How sure: {item['record']['right']} of {seen} right." if seen else "  - How sure: not known.")
        lines.append("")
    lines += ["## Limits", ""] + [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def _escape(text):
    """Keep paper and model text from becoming live Markdown or HTML."""
    text = text.replace("\\", "\\\\").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"([\[\]`*_|!])", r"\\\1", text)

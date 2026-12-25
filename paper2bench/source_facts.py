"""Deterministic reading of numbers, symbols, names and locators in text.

Nothing here calls a model. These helpers decide whether two passages state the
same number, bind it to the same parameter, or point at the same figure. They do
not decide whether one sentence entails another.

PDF text loses superscripts, splits words across lines and swaps in look-alike
characters. A damaged number such as "10-8" therefore keeps every plausible
reading and is marked ambiguous instead of being silently resolved.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

MAX_TOKENS = 1_500_000
_ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff\u00ad"
_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe63\uff0d"
_SPACES = "\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
_QUOTES = {"\u2018": "'", "\u2019": "'", "\u201b": "'", "\u2032": "'", "\u201c": '"', "\u201d": '"',
           "\u201f": '"', "\u2033": '"'}
_SAME_LENGTH = {**{ord(c): "-" for c in _DASHES}, **{ord(c): " " for c in _SPACES + _ZERO_WIDTH},
                **{ord(k): v for k, v in _QUOTES.items()}}
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_GROUPED = re.compile(r"(?<=[0-9])[\u00a0\u2009\u202f](?=[0-9]{3}(?![0-9]))")

GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ϵ": "epsilon", "ζ": "zeta",
         "η": "eta", "θ": "theta", "ϑ": "theta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu", "µ": "mu",
         "ν": "nu", "ξ": "xi", "π": "pi", "ρ": "rho", "σ": "sigma", "ς": "sigma", "τ": "tau", "υ": "upsilon",
         "φ": "phi", "ϕ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega", "Γ": "gamma", "Δ": "delta", "Θ": "theta",
         "Λ": "lambda", "Ξ": "xi", "Π": "pi", "Σ": "sigma", "Φ": "phi", "Ψ": "psi", "Ω": "omega"}
_GREEK_NAMES = frozenset(GREEK.values()) | {"varepsilon", "vartheta", "varphi"}
_GREEK_ALIASES = {"varepsilon": "epsilon", "vartheta": "theta", "varphi": "phi"}
# Function words carry the shape of a schedule or objective: dropping "sqrt" turns
# a decaying step size into a constant one, so they are never treated as filler.
FUNCTIONS = {"√": "sqrt", "sqrt": "sqrt", "squareroot": "sqrt", "log": "log", "ln": "log", "logarithm": "log",
             "logarithmic": "log", "exp": "exp", "exponential": "exp", "max": "max", "maximum": "max",
             "min": "min", "minimum": "min", "argmax": "argmax", "argmin": "argmin", "mod": "mod", "modulo": "mod",
             "median": "median"}
_NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                 "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
                 "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
                 "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
                 "hundred": 100, "thousand": 1000}
_MULTIPLIERS = {"k": 3, "thousand": 3, "million": 6, "billion": 9, "bn": 9}
_STOP = frozenset("""a an the of in on at to for from by with without within into onto over under and or nor but if
then than that this these those it its is are was were be been being as such so we our us you your they their he she
i can could may might must shall should will would do does did done has have had having not no any all each every both
either neither only also more most less least very same other another per via between among during while when where
which who whom whose what how why there here about above below after before again further once out up down off
""".split())
# Words that appear in nearly every method section identify no particular setting.
_GENERIC = frozenset("""use used using uses train trained training model models data dataset datasets result results
value values set sets number numbers experiment experiments task tasks procedure record records report reports run runs
test tests testing method methods paper papers section table figure define defined definition compute computed computes
computing calculate calculated apply applied applying follow following follows ensure based given different specific
perform performed performance evaluate evaluated evaluation evaluating example examples step steps process processes
include including includes required require requires requirement requirements provide provided show shown shows setting
settings parameter parameters configuration
""".split())


@dataclass(frozen=True)
class Token:
    kind: str                       # word | number | symbol | name | function | punct
    start: int
    end: int
    text: str
    norm: str = ""
    readings: tuple = ()            # possible numeric values, the literal one first
    percent: bool = False
    negative: bool = False
    ambiguous: bool = False         # every reading is plausible, as in "10-8"
    spelled: bool = False           # written as a word ("three")
    prefix: str = ""                # "top" in "top-5"
    suffix: str = ""                # "GB" in "16GB"


@dataclass(frozen=True)
class Locator:
    kind: str
    label: str
    start: int
    end: int
    text: str


@dataclass
class Reading:
    """One text, lexed once, with sentence boundaries for local context."""
    text: str
    tokens: list = field(default_factory=list)


def same_length_text(text):
    """Swap look-alike characters one for one, so offsets still address the source."""
    return _GROUPED.sub(",", text).translate(_SAME_LENGTH)


def _decimal(text, exponent=0):
    try:
        value = Decimal(text.replace(",", ""))
        if abs(exponent) > 400:
            return None
        value = value.scaleb(exponent) if exponent else value
        # normalize() also maps 0.10 to 0.1 and 30000 to 3E+4, which compare equal.
        return value.normalize() + 0
    except (InvalidOperation, ValueError, OverflowError):
        return None


_BODY = r"(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]{1,40}(?:\.[0-9]{1,40})?|\.[0-9]{1,40})"
_LEXER = re.compile(rf"""
    (?P<scientific>(?<![A-Za-z0-9_.])(?P<sci_sign>-)?(?P<sci_body>{_BODY})\s?[x×*·⋅]\s?10
        (?:\s?(?:\^|\*\*)\s?\{{?\s?(?P<sci_exp>[+-]?\s?[0-9]{{1,3}})\}}?
          |(?P<sci_sup>[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]{{1,3}})
          |\s?(?P<sci_flat>-\s?[0-9]{{1,2}}|[0-9]{{1,2}}))(?![0-9]))
  | (?P<power>(?<![A-Za-z0-9_.])10(?:\s?(?:\^|\*\*)\s?\{{?\s?(?P<pow_exp>[+-]?\s?[0-9]{{1,3}})\}}?
          |(?P<pow_sup>[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]{{1,3}}))(?![0-9]))
  | (?P<flat>(?<![A-Za-z0-9_.-])10-(?P<flat_exp>[0-9]{{1,2}})(?![0-9.%]|\s?%))
  | (?P<spaced>(?<![A-Za-z0-9_.,-])[0-9]{{1,3}}(?:\ [0-9]{{3}}){{1,3}}(?![0-9.,%A-Za-z]|\ [0-9]))
  | (?P<ident>(?<![A-Za-z0-9_\\])[A-Za-z][A-Za-z]*(?:[_-]?\{{?[A-Za-z]*[0-9][A-Za-z0-9]*\}}?|[-_.][A-Za-z0-9]+)*
        (?<=[0-9A-Za-z}}]))
  | (?P<number>(?<![A-Za-z0-9_.])(?P<sign>(?<![\w)\]}}])-)?(?P<body>{_BODY})(?![0-9]|\.[0-9])
        (?P<exp>[eE][+-]?[0-9]{{1,3}}(?![0-9A-Za-z]))?(?P<suffix>[A-Za-z]{{1,12}})?)
  | (?P<latex>\\[A-Za-z]+)
  | (?P<greek>[α-ωΑ-Ωϵϕϑµ])
  | (?P<root>√)
  | (?P<word>[^\W\d_]+)
  | (?P<punct>\S)
""", re.X)
_ENUMERATOR = re.compile(r"^[ \t]*(?:[-*+•][ \t]+)?(?:\*\*)?[0-9]{1,3}[.)](?=[ \t])", re.M)


def _exponent(text):
    return int(text.translate(_SUPERSCRIPT).replace(" ", ""))


def _split_identifier(raw):
    """Classify a letter-led token that may contain digits or hyphens."""
    compact = raw.replace("{", "").replace("}", "")
    parts = [part for part in re.split(r"[-_.]", compact) if part]
    has_digit = any(c.isdigit() for c in compact)
    lead = re.match(r"[A-Za-z]+", compact).group(0)
    rest = compact[len(lead):].lstrip("_")
    lowered = lead.lower()
    if (lowered in _GREEK_NAMES or len(lead) == 1) and re.fullmatch(r"[0-9]{0,2}|[A-Za-z]{1,2}[0-9]?(?:-[0-9])?", rest):
        base = _GREEK_ALIASES.get(lowered, lowered)
        if len(lead) == 1 and not rest:
            return None  # A bare letter is lexed as a word; context decides.
        return "symbol", base + (rest if rest.isdigit() else ""), ""
    if not has_digit:
        return None
    if len(parts) == 2 and parts[1].isdigit() and parts[0].isalpha() and "-" in compact and (
            parts[0].islower() and len(parts[0]) <= 6 and parts[0] not in {"gpt", "bert", "claude", "llama", "opt", "text"}):
        return "prefixed", parts[0], parts[1]          # top-5, k-1, level-2
    return "name", re.sub(r"[^a-z0-9]", "", compact.lower()), ""


def lex(text):
    """Tokenize without changing offsets."""
    if not isinstance(text, str):
        raise TypeError("Text is required")
    clean = same_length_text(text)
    enumerators = {match.end() - 1 for match in _ENUMERATOR.finditer(clean)}
    tokens = []

    def number(start, end, readings, **extra):
        values = tuple(dict.fromkeys(value for value in readings if value is not None))
        if values:
            tokens.append(Token("number", start, end, text[start:end], readings=values, **extra))

    position = 0
    while True:
        match = _LEXER.search(clean, position)
        if match is None:
            break
        if len(tokens) > MAX_TOKENS:
            raise ValueError("Text exceeds the supported token count")
        start, end, kind = match.start(), match.end(), match.lastgroup
        groups = match.groupdict()
        position = end
        if groups["scientific"] is not None:
            flat = groups["sci_flat"]
            if flat is not None:
                # "3 x 104" is 3x10^4 after PDF extraction, or a literal product.
                flat = flat.replace(" ", "")
                values = [_decimal(groups["sci_body"], int(flat)), _decimal(groups["sci_body"]),
                          _decimal("10" + flat.lstrip("-")) if not flat.startswith("-") else None]
            else:
                values = [_decimal(groups["sci_body"], _exponent(groups["sci_exp"] or groups["sci_sup"]))]
            number(start, end, values, negative=bool(groups["sci_sign"]), ambiguous=flat is not None)
        elif groups["power"] is not None:
            number(start, end, [_decimal("1", _exponent(groups["pow_exp"] or groups["pow_sup"]))])
        elif groups["flat"] is not None:
            exponent = int(groups["flat_exp"])
            number(start, end, [_decimal("1", -exponent), _decimal("10"), _decimal(str(exponent))], ambiguous=True)
        elif groups["spaced"] is not None:
            parts = match.group("spaced").split(" ")
            number(start, end, [_decimal("".join(parts)), *(_decimal(part) for part in parts)], ambiguous=True)
        elif groups["ident"] is not None:
            raw = match.group("ident")
            split = _split_identifier(raw)
            if split is None:
                # Plain or hyphenated words: emit each part as its own word.
                for part in re.finditer(r"[A-Za-z]+", raw):
                    _word(tokens, text, start + part.start(), start + part.end())
            elif split[0] == "prefixed":
                digits = raw.rindex(split[2])
                _word(tokens, text, start, start + len(split[1]))
                number(start + digits, end, [_decimal(split[2])], prefix=split[1])
            else:
                tokens.append(Token(split[0], start, end, text[start:end], norm=split[1]))
        elif groups["number"] is not None:
            suffix = groups["suffix"] or ""
            exponent = int(groups["exp"][1:]) if groups["exp"] else 0
            literal = _decimal(groups["body"], exponent)
            if start + len(groups["sign"] or "") + len(groups["body"]) in enumerators and not suffix:
                continue  # "3. Train the model": the 3 numbers the list, not the experiment.
            tail = clean[end:end + 10]
            percent = bool(re.match(r"\s?(?:%|percent\b|per cent\b)", tail)) or suffix.lower() == "percent"
            power = _MULTIPLIERS.get(suffix.lower()) if suffix != "K" or literal is not None else None
            following = re.match(r"\s(thousand|million|billion)\b", tail + clean[end + 10:end + 12], re.I)
            if suffix in {"M", "B"}:
                power = 6 if suffix == "M" else 9
            if following and not suffix:
                power = _MULTIPLIERS[following.group(1).lower()]
            values = [literal]
            if power:
                values = [_decimal(groups["body"], exponent + power), literal]
            number(start, end, values, percent=percent, negative=bool(groups["sign"]), suffix=suffix)
        elif groups["latex"] is not None:
            name = match.group("latex")[1:].lower()
            name = _GREEK_ALIASES.get(name, name)
            if name in _GREEK_NAMES:
                tokens.append(Token("symbol", start, end, text[start:end], norm=name))
            elif name in FUNCTIONS:
                tokens.append(Token("function", start, end, text[start:end], norm=FUNCTIONS[name]))
        elif groups["greek"] is not None:
            tokens.append(Token("symbol", start, end, text[start:end], norm=GREEK[match.group("greek")]))
        elif groups["root"] is not None:
            tokens.append(Token("function", start, end, "√", norm="sqrt"))
        elif groups["word"] is not None:
            _word(tokens, text, start, end)
        elif kind == "punct":
            tokens.append(Token("punct", start, end, text[start:end], norm=clean[start:end]))
    return Reading(text, _join_subscripts(_join_square_root(tokens), clean))


def _word(tokens, text, start, end):
    raw = text[start:end]
    folded = unicodedata.normalize("NFKC", raw).casefold()
    if folded in FUNCTIONS:
        tokens.append(Token("function", start, end, raw, norm=FUNCTIONS[folded]))
    elif folded in _GREEK_NAMES:
        tokens.append(Token("symbol", start, end, raw, norm=_GREEK_ALIASES.get(folded, folded)))
    elif folded in _NUMBER_WORDS:
        tokens.append(Token("number", start, end, raw, norm=folded, spelled=True,
                            readings=(Decimal(_NUMBER_WORDS[folded]).normalize() + 0,)))
    else:
        tokens.append(Token("word", start, end, raw, norm=folded))


def _join_square_root(tokens):
    """Read the words "square root" as the function they name."""
    joined, skip = [], False
    for left, right in zip(tokens, tokens[1:] + [None]):
        if skip:
            skip = False
            continue
        if left.kind == "word" and left.norm in {"square", "squared"} and right and right.kind == "word" and right.norm in {"root", "roots"}:
            joined.append(Token("function", left.start, right.end, left.text + " " + right.text, norm="sqrt"))
            skip = True
        else:
            joined.append(left)
    return joined


def _join_subscripts(tokens, clean):
    """Rejoin a symbol and the subscript that PDF extraction spaced apart."""
    result, index = [], 0
    while index < len(tokens):
        token = tokens[index]
        single = token.kind == "word" and len(token.norm) == 1 and token.norm.isascii()
        if (token.kind == "symbol" and not token.norm[-1].isdigit()) or single:
            cursor = index + 1
            while cursor < len(tokens) and tokens[cursor].kind == "punct" and tokens[cursor].norm in "_{" and cursor - index <= 2:
                cursor += 1
            digit = tokens[cursor] if cursor < len(tokens) else None
            if digit and digit.kind == "number" and re.fullmatch(r"[0-9]{1,2}", digit.text):
                adjacent = clean[token.end:digit.start].strip(" _{") == "" and digit.start - token.end <= 3
                after = clean[digit.end:digit.end + 3].lstrip("} ")
                explicit = "_" in clean[token.end:digit.start] or digit.start == token.end
                if adjacent and (explicit or after[:1] in {"=", ",", ")", "∈", "<", ">", "≈"}):
                    end = digit.end + (1 if clean[digit.end:digit.end + 1] == "}" else 0)
                    result.append(Token("symbol", token.start, end, "", norm=token.norm + str(int(digit.text))))
                    index = cursor + (2 if end > digit.end else 1)
                    continue
        result.append(token)
        index += 1
    return result


def stem(word):
    """Conflate ordinary English inflections. Deliberately small and symmetric."""
    word = word.casefold()
    if len(word) <= 3 or not word.isalpha():
        return word
    for suffix in ("izations", "ization", "izing", "ized", "izes", "ize", "isations", "isation", "ising", "ised", "ises", "ise"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)] + "iz"
    for suffix, minimum in (("ations", 3), ("ation", 3), ("ating", 3), ("ated", 3), ("ates", 3), ("ators", 3),
                            ("ator", 3), ("ate", 3), ("ions", 4), ("ion", 4), ("ings", 4), ("ing", 3), ("ies", 3),
                            ("ed", 3), ("es", 4), ("s", 3), ("ly", 4), ("y", 4), ("e", 3)):
        if word.endswith(suffix) and len(word) - len(suffix) >= minimum:
            if suffix == "s" and word.endswith("ss"):
                return word
            base = word[:-len(suffix)]
            if suffix in {"ing", "ed", "ings"} and len(base) > 3 and base[-1] == base[-2] and base[-1] not in "sl":
                base = base[:-1]
            if suffix in {"ing", "ed", "ings", "es", "s"} and base.endswith("e") and len(base) > 3:
                base = base[:-1]
            return base
    return word


# Pairs that papers and drafts use interchangeably for one operation or quantity.
_SAME_TERM = {"stepsize": "step size", "lr": "learn rat", "minibatch": "batch", "mean": "averag", "avg": "averag",
              "clip": "project", "truncat": "project", "initializ": "init", "initialis": "init", "largest": "max",
              "biggest": "max", "smallest": "min", "hyperparameter": "parameter", "neighbour": "neighbor",
              "behaviour": "behavior"}


def term(word):
    value = stem(word)
    return _SAME_TERM.get(value, _SAME_TERM.get(word.casefold(), value))


_STOP_TERMS = _STOP | {term(word) for word in _GENERIC} | {stem(word) for word in _GENERIC}


def content_terms(tokens):
    """Terms that can identify a particular method, metric or setting."""
    found = set()
    for token in tokens:
        if token.kind == "word" and len(token.norm) > 2 and token.norm not in _STOP:
            value = term(token.norm)
            if value not in _STOP_TERMS:
                found.add(value)
        elif token.kind == "symbol" and (token.norm.rstrip("0123456789") in _GREEK_NAMES or token.norm[-1].isdigit()):
            found.add(token.norm)
        elif token.kind in {"name", "function"}:
            found.add(token.norm)
    return found


def functions(tokens):
    return {token.norm for token in tokens if token.kind == "function"}


def values(token):
    """Values that state the same quantity, so 60% and 0.6 agree."""
    result = set(token.readings)
    if token.percent:
        result.update(value / 100 for value in token.readings)
    return result


def same_value(draft, source):
    """Whether a source number states the value a draft number claims."""
    claimed = draft.readings if draft.ambiguous else draft.readings[:1]
    if set(claimed) & set(source.readings):
        return True
    if draft.percent != source.percent:
        percent, plain = (draft, source) if draft.percent else (source, draft)
        return any(value / 100 in plain.readings[:1] for value in percent.readings[:1])
    return False


def rounds_to(draft, source):
    """Whether the draft states the source value at a coarser precision."""
    claimed, exact = draft.readings[0], source.readings[0]
    if claimed == exact or not claimed or not exact:
        return False
    digits = len(claimed.normalize().as_tuple().digits)
    if digits < 2 or digits >= len(exact.normalize().as_tuple().digits):
        return False
    try:
        quantum = Decimal(1).scaleb(exact.adjusted() - digits + 1)
        return (exact / quantum).to_integral_value() * quantum == claimed
    except InvalidOperation:
        return False


_CONNECTORS = frozenset({"=", ":", "≈", "≃", "~", "←", "of", "is", "to", "at", "as", "was", "are", "be", "equals",
                         "equal", "set", "fixed", "about", "approximately", "roughly", "around", "exactly", "only"})
_SENTENCE_END = frozenset({".", ";", "?", "!"})
_OPEN = frozenset({"(", "[", "{", '"', "'", "`", "*", "$", "+", "<", ">", "≤", "≥"})


def _binds(token):
    return token.kind == "symbol" or (token.kind in {"word", "function"} and token.norm not in _STOP
                                      and token.norm not in _CONNECTORS and (len(token.norm) > 1 or token.norm.isascii()))


def bindings(tokens, index):
    """Names that a number is attached to, such as {"beta1"} or {"batch size"}.

    Only explicit local attachment counts: "beta1 = 0.9", "batch size of 256",
    "90 epochs". A shared sentence alone never binds a value to a parameter.
    """
    names, connected = set(), False
    cursor, skipped = index - 1, 0
    while cursor >= 0 and skipped < 5:
        token = tokens[cursor]
        if token.kind == "punct" and token.norm in _SENTENCE_END | {","}:
            break
        if token.norm in _CONNECTORS or (token.kind == "punct" and token.norm in _OPEN | {"-"}):
            connected = connected or token.norm in _CONNECTORS
            cursor, skipped = cursor - 1, skipped + 1
            continue
        break
    if cursor >= 0 and _binds(tokens[cursor]) and not (tokens[cursor].kind == "word" and len(tokens[cursor].norm) == 1 and not connected):
        nearest = tokens[cursor]
        if nearest.kind == "symbol":
            names.add(nearest.norm)
        else:
            head = term(nearest.norm)
            previous = tokens[cursor - 1] if cursor else None
            if previous is not None and previous.kind == "word" and previous.norm not in _STOP and previous.norm not in _CONNECTORS and len(previous.norm) > 1:
                names.add(term(previous.norm) + " " + head)
            elif connected or len(nearest.norm) == 1:
                names.add(head)
            else:
                names.add(head)
    # "90 epochs", "10, 20 and 30 documents", "12 attention heads". Cross a comma
    # only to reach another number: "lr=0.1, momentum=0.9" is two settings.
    cursor = index + 1
    while cursor < len(tokens) and cursor - index <= 12:
        if tokens[cursor].norm == "%" or tokens[cursor].kind == "number":
            cursor += 1
            continue
        ahead = cursor
        while ahead < len(tokens) and ahead - cursor < 3 and tokens[ahead].norm in {",", "and", "or", "to", "-", "/"}:
            ahead += 1
        if ahead == cursor:
            break
        if ahead < len(tokens) and tokens[ahead].kind == "number":
            cursor = ahead
        elif tokens[cursor].norm == "-" and ahead == cursor + 1:
            cursor = ahead  # "5-fold"
        else:
            break
    if cursor < len(tokens) and tokens[cursor].kind == "word" and len(tokens[cursor].norm) > 1 and tokens[cursor].norm not in _STOP:
        first = tokens[cursor]
        following = tokens[cursor + 1] if cursor + 1 < len(tokens) else None
        names.add("#" + term(first.norm))
        if following is not None and following.kind == "word" and following.norm not in _STOP and len(following.norm) > 1:
            names.add("#" + term(first.norm) + " " + term(following.norm))
            names.add("#" + term(following.norm))
    return names


# Left-bound phrases and counted nouns specific enough that two different values
# in the same paper mean a disagreement rather than two unrelated quantities.
_PARAMETER_PHRASES = frozenset({
    "learn rat", "step size", "batch size", "weight decay", "momentum", "dropout", "temperatur", "epoch", "iter",
    "hidden siz", "hidden dimens", "window siz", "beam siz", "beam width", "kernel siz", "embed siz", "embed dimens",
    "horizon", "discount factor", "pati", "toleranc", "cutoff", "confidenc level", "significanc level", "sampl siz"})
_PARAMETER_PHRASES = _PARAMETER_PHRASES | {" ".join(term(part) for part in phrase.split()) for phrase in (
    "learning rate", "step size", "batch size", "weight decay", "hidden size", "hidden dimension", "window size",
    "beam size", "beam width", "kernel size", "embedding size", "embedding dimension", "discount factor",
    "confidence level", "significance level", "sample size", "warmup steps", "random seed", "population size",
    "mutation rate", "damping factor", "time step", "grid size", "mesh size", "burn in", "decay rate")} | {
    term(word) for word in ("momentum", "dropout", "temperature", "epochs", "iterations", "horizon", "patience",
                            "tolerance", "cutoff", "seed", "capacity", "threshold", "radius")}
_COUNTED = frozenset("#" + term(word) for word in (
    "epochs", "iterations", "rounds", "layers", "heads", "folds", "seeds", "trees", "clusters", "repetitions",
    "replicates", "trials", "restarts", "participants", "subjects", "documents", "machines", "jobs", "nodes"))


def is_parameter(name):
    """Whether a bound name is specific enough to support a conflict finding."""
    if name in _COUNTED or name in _PARAMETER_PHRASES:
        return True
    base = name.rstrip("0123456789")
    return base in _GREEK_NAMES


_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11,
          "XII": 12, "XIII": 13, "XIV": 14, "XV": 15}
_LOCATOR_KINDS = {"figure": "figure", "figures": "figure", "fig": "figure", "figs": "figure", "table": "table",
                  "tables": "table", "tab": "table", "section": "section", "sections": "section", "sec": "section",
                  "§": "section", "algorithm": "algorithm", "algorithms": "algorithm", "alg": "algorithm",
                  "equation": "equation", "equations": "equation", "eq": "equation", "eqs": "equation",
                  "eqn": "equation", "theorem": "theorem", "theorems": "theorem", "lemma": "lemma",
                  "corollary": "corollary", "proposition": "proposition", "appendix": "appendix"}
_LOCATOR = re.compile(
    r"(?<![A-Za-z])(?P<kind>Figures?|Figs?|Tables?|Tab|Sections?|Sec|§|Algorithms?|Alg|Equations?|Eqs?|Eqn|Theorems?|"
    r"Lemma|Corollary|Proposition|Appendix)\.?[ \t\n]*\(?(?P<label>[A-Z]?[0-9]{1,3}(?:\.[0-9]{1,3}){0,3}|[IVX]{1,5}(?![A-Za-z])|"
    r"[A-Z](?:\.[0-9]{1,3}){0,3}(?![A-Za-z]))", re.I)


def _label(kind, raw):
    raw = raw.strip(".")
    if raw.upper() in _ROMAN and raw.isupper() and kind in {"figure", "table", "section", "algorithm"}:
        return str(_ROMAN[raw.upper()])
    return raw.upper()


def locators(text):
    """Explicit pointers such as "Figure 5" or "Table II", with source offsets."""
    clean = same_length_text(text)
    result = []
    for match in _LOCATOR.finditer(clean):
        kind = _LOCATOR_KINDS[match.group("kind").lower()]
        raw = match.group("label")
        if raw.isalpha() and (not raw.isupper() or (kind not in {"appendix"} and raw not in _ROMAN)):
            continue  # "table a", "section of": prose, not a pointer.
        result.append(Locator(kind, _label(kind, raw), match.start(), match.end(), text[match.start():match.end()]))
    return result


def locator_labels(text):
    """Every label a source defines or mentions, by kind."""
    found = {}
    for locator in locators(text):
        found.setdefault(locator.kind, set()).add(locator.label)
    clean = same_length_text(text)
    # Numbered headings name sections without the word "Section".
    for match in re.finditer(r"(?m)^[ \t]*([0-9]{1,2}(?:\.[0-9]{1,2}){0,3})\.?[ \t]+[A-Z][^\n]{2,90}$", clean):
        found.setdefault("section", set()).add(match.group(1))
    for match in re.finditer(r"(?m)^[ \t]*([IVX]{1,5})\.[ \t]+[A-Z][^\n]{2,90}$", clean):
        if match.group(1) in _ROMAN:
            found.setdefault("section", set()).add(str(_ROMAN[match.group(1)]))
    for match in re.finditer(r"(?m)^[ \t]*([A-Z](?:\.[0-9]{1,2}){0,3})\.?[ \t]+[A-Z][A-Za-z][^\n]{1,90}$", clean):
        found.setdefault("appendix", set()).add(match.group(1))
        found.setdefault("section", set()).add(match.group(1))
    # Display equations carry only a trailing "(5)".
    for match in re.finditer(r"(?m)\(([A-Z]?[0-9]{1,3}(?:\.[0-9]{1,2})?)\)[ \t]*$", clean):
        found.setdefault("equation", set()).add(match.group(1).upper())
    return found


_NUMERAL = re.compile(
    r"(?:(?<![\w)\]}])-)?(?:10-[0-9]{1,2}(?![0-9])|"
    r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])|[0-9]+)(?:\.[0-9]+)*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)(?:\s?%)?")


def whole_numbers(text, start, end):
    """Widen a slice until it no longer starts or stops partway through a number.

    "rate of 0.1" occurs inside "rate of 0.15", and "0.5" inside "-0.5". Neither
    slice says what the source says.
    """
    left, right = max(0, start - 64), min(len(text), end + 64)
    clean = same_length_text(text[left:right])
    for match in _NUMERAL.finditer(clean):
        low, high = match.start() + left, match.end() + left
        if low < start < high:
            start = low
        if low < end < high:
            end = high
    return start, end


def cuts_number(text, start, end):
    return whole_numbers(text, start, end) != (start, end)


def compact(text):
    """Letters and digits only, for names that vary in spacing and hyphenation."""
    return re.sub(r"[^a-z0-9α-ω]", "", unicodedata.normalize("NFKC", text).casefold())

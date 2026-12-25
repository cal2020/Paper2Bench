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
from difflib import SequenceMatcher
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
             "negative": "negative", "reciprocal": "inverse", "inverse": "inverse",
             "cumulative": "cumulative", "median": "median", "mean": "mean", "average": "mean", "averages": "mean", "averaged": "mean",
             "averaging": "mean", "avg": "mean", "sum": "sum", "sums": "sum", "summed": "sum", "summing": "sum",
             "summation": "sum"}
# Everyday metric abbreviations, used when the paper itself never defines one.
_METRIC_NAMES = {"mae": "mean absolute error", "mse": "mean squared error", "rmse": "root mean squared error",
                 "mape": "mean absolute percentage error", "auc": "area under curve", "iou": "intersection over union"}
_NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                 "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
                 "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
                 "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
                 "hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}
_MULTIPLIERS = {"k": 3, "thousand": 3, "million": 6, "billion": 9, "bn": 9}
_STOP = frozenset("""a an the of in on at to for from by with without within into onto over under and or nor but if
then than that this these those it its is are was were be been being as such so we our us you your they their he she
i can could may might must shall should will would do does did done has have had having not no any all each every both
either neither only also more most less least very same other another per via between among during while when where
which who whom whose what how why there here about above below after before again further once out up down off
never cannot nothing none whether until regardless however therefore thus hence instead rather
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
_PERCENTILE = re.compile(r"[pP](?:50|75|90|95|98|99)(?:\.[0-9]{1,3})?")
_SQUARED = re.compile(r"(?:[kcdmnu]m|ft)[23]")
_PERCENT = re.compile(r"\s?(?:(?:wt|vol|mol|at)\.?\s?)?(?:%|percent\b|per cent\b)")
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
    clean = re.sub(r"(?<=[0-9])[xX](?=[0-9])", "×", same_length_text(text))     # "256x256" holds two numbers.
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
            if _PERCENTILE.fullmatch(raw):
                number(start + 1, end, [_decimal(raw[1:])])                          # "p99.9" is the 99.9th percentile.
            elif _SQUARED.fullmatch(raw):
                tokens.append(Token("word", start, end, text[start:end], norm=raw))   # "cm2" is a unit, not a name.
            elif split is None:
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
            percent = bool(_PERCENT.match(clean, end)) or suffix.lower() == "percent"
            power = _MULTIPLIERS.get(suffix.lower()) if suffix != "K" or literal is not None else None
            following = re.match(r"\s(thousand|million|billion)\b", tail + clean[end + 10:end + 12], re.I)
            if suffix in {"M", "B"}:
                power = 6 if suffix == "M" else 9
            if following and not suffix:
                power = _MULTIPLIERS[following.group(1).lower()]
                end = position = end + following.end()              # "2 million" is one number, not two.
            values = [literal]
            if power:
                values = [_decimal(groups["body"], exponent + power), literal]
            counted = None if percent else _COUNTED_IN.match(clean, start + len(groups["sign"] or "") + len(groups["body"]))
            if counted:
                values = [_decimal(groups["body"], 9 if counted[1] == "G" else 6 if counted[1] == "M" else 3)]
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
    return Reading(text, _join_subscripts(_read_spans(_join_number_words(_read_parts_per(_join_square_root(tokens), text), text), text), clean))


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


def _join_number_words(tokens, text):
    """Read "thirty-five" as 35, "a hundred and four" as 104 and "half a million" as 500,000."""
    result, index = [], 0
    while index < len(tokens):
        value, stop = _spelled_number(tokens, text, index)
        if stop > index + 1:
            first, last = tokens[index], tokens[stop - 1]
            result.append(Token("number", first.start, last.end, text[first.start:last.end], norm=str(value), spelled=True,
                                readings=(Decimal(value).normalize() + 0,)))
        else:
            result.append(tokens[index])
        index = max(stop, index + 1)
    return result


# Without "second": a "thirty-second epoch" lasts 30 seconds.
_ORDINALS = {"first": 1, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9}


def _spelled_number(tokens, text, start):
    """The value of the number written in words from ``start`` on, and the token after it."""
    def word(index):
        """The number word at ``index`` if it follows the one before it directly, else 0."""
        if index >= len(tokens) or not tokens[index].spelled or index > start and tokens[index].start - tokens[index - 1].end > 2:
            return 0
        return int(tokens[index].readings[0])

    def says(index, *words):
        return [token.norm for token in tokens[index:index + len(words)] if token.kind == "word"] == list(words)

    index = start
    if tokens[start].kind == "word" and tokens[start].norm in {"a", "an", "half"}:
        if tokens[start].norm == "half":
            index += 2 if says(start + 1, "a") else 1
            return (Decimal(word(index)) / 2, index + 1) if word(index) >= 100 else (0, start)
        if word(start + 1) < 100:
            return 0, start
        index += 1
    elif not word(start):
        return 0, start
    total, group, scale = 0, 1 if index > start else 0, 10 ** 12
    while True:
        value = word(index)
        if value >= 1000 and (group or index == start) and value < scale:
            total, group, scale = total + max(group, 1) * value, 0, value
        elif value == 100 and (1 <= group <= 99 or index == start):
            group = max(group, 1) * 100
        elif 20 <= value <= 90 and group % 100 == 0 or 1 <= value <= 19 and (group % 100 == 0 or value <= 9 and group % 100 >= 20 and group % 10 == 0):
            group += value
        else:
            break
        index += 1
        if (total or group >= 100) and group % 100 == 0 and says(index, "and") and 1 <= word(index + 1) < 100:
            # "a hundred and four" is one number, "one hundred and two hundred" are two.
            after = index + 2 + (word(index + 1) >= 20 and 1 <= word(index + 2) <= 9)
            if word(after) < 100 or word(after) >= 1000 and 100 <= group and word(after) < scale:
                index += 1
    if index == start + 1 and not tokens[start].spelled or index == start:
        return 0, start
    if group % 100 >= 20 and group % 10 == 0 and index < len(tokens) and tokens[index].norm in _ORDINALS and text[tokens[index - 1].end:tokens[index].start] == "-":
        return total + group + _ORDINALS[tokens[index].norm], index + 1
    if not total and group < 100 and says(index, "and", "a", "half"):
        scale = word(index + 3) if word(index + 3) >= 100 else 1
        return (group + Decimal("0.5")) * scale, index + 3 + (scale > 1)
    return total + group, index


def _read_parts_per(tokens, text):
    """Read "parts per million" as the unit ppm, not as the number 1,000,000."""
    result, index = [], 0
    while index < len(tokens):
        part, per, scale = (tokens[index:index + 3] + [None] * 3)[:3]
        if scale is not None and part.norm in {"part", "parts"} and per.norm == "per" and scale.norm in _PARTS_PER:
            result.append(Token("word", part.start, scale.end, text[part.start:scale.end], norm=_PARTS_PER[scale.norm]))
            index += 3
        else:
            result.append(tokens[index])
            index += 1
    return result


_PARTS_PER = {"million": "ppm", "billion": "ppb", "thousand": "parts-per-thousand", "hundred": "parts-per-hundred"}
# "kops" counts thousands of operations; "km" is a unit of its own.
_COUNTED_IN = re.compile(r"\s?([kKMG])(?:i?ops?|req(?:uest)?s?|[rqt]ps|tok(?:en)?s?|txns?|msgs?|messages?|events?|rows?|records?|samples?|flops?|"
                         r"steps?|params?|parameters?|reads?|writes?|queries|transactions?)\b")


def _read_spans(tokens, text):
    """Read "an hour" as 1 hour and "half an hour" or "every half hour" as 0.5 hours."""
    result, index = [], 0
    while index < len(tokens):
        token = tokens[index]
        after = tokens[index + 1:index + 3]
        half = token.kind == "word" and token.norm == "half"
        link = after[:1] and (after[0].norm in {"a", "an"} or after[0].norm == "-")
        noun = after[1] if half and link and len(after) > 1 else after[0] if after else None
        if noun is not None and noun.kind == "word" and noun.norm in _SPANS and (half or token.kind == "word" and token.norm in {"a", "an"}):
            last = after[0] if half and link else token
            result.append(Token("number", token.start, last.end, text[token.start:last.end], norm="0.5" if half else "1", spelled=True,
                                readings=(Decimal("0.5" if half else "1"),)))
            index += 2 if half and link else 1
        else:
            result.append(token)
            index += 1
    return result


_SPANS = {"minute", "hour", "day", "week", "ppm", "ppb", *(f"{size}met{end}" for size in ("", "nano", "micro", "milli", "centi", "kilo") for end in ("er", "re"))}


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
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith(("ches", "shes", "sses", "xes", "zes")) and len(word) > 5:
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for suffix in ("ization", "izing", "ized", "ize", "isation", "ising", "ised", "ise"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)] + "iz"
    for suffix, minimum in (("ment", 5), ("ation", 3), ("ating", 3), ("ated", 3), ("ator", 3), ("ate", 3), ("ion", 4), ("ing", 3),
                            ("ical", 4), ("ic", 4), ("ed", 3), ("ly", 4), ("y", 3), ("e", 3)):
        if word.endswith(suffix) and len(word) - len(suffix) >= minimum:
            base = word[:-len(suffix)]
            if suffix in {"ing", "ed"} and len(base) > 3 and base[-1] == base[-2] and base[-1] not in "sl":
                base = base[:-1]
            return base
    return word


# Pairs that papers and drafts use interchangeably for one operation or quantity.
_SAME_TERM = {"stepsize": "step siz", "lr": "learn rat", "minibatch": "batch", "clip": "project", "truncat": "project",
              "initializ": "init", "initial": "init", "hyperparameter": "parameter", "neighbour": "neighbor",
              "behaviour": "behavior", "optimizer": "optimiz", "optimiser": "optimiz", "closest": "nearest",
              "begin": "start", "convolutional": "convolu", "convolution": "convolu", "largest": "max", "biggest": "max",
              "highest": "max", "greatest": "max", "smallest": "min", "lowest": "min", "least": "min",
              "analysis": "analyz", "analys": "analyz", "analyt": "analyz", "proport": "shar", "fract": "shar",
              "percentag": "shar", "percent": "shar", "scal": "multipl", "retain": "keep", "discard": "remov", "drop": "remov",
              "exclud": "remov", "omit": "remov", "pick": "select", "choos": "select", "chosen": "select", "sampl": "sampl",
              "reserv": "hold", "pair": "pair", "demonstr": "exampl"}


def term(word):
    value = stem(word)
    return _SAME_TERM.get(value, _SAME_TERM.get(word.casefold(), value))


_STOP_TERMS = _STOP | {term(word) for word in _GENERIC} | {stem(word) for word in _GENERIC}
# Everyday words a faithful draft may freely reword; technical nouns it will not.
EVERYDAY = frozenset(term(word) for word in """
contain hold keep place put take draw select choose pick get give make count measure start begin end finish last stay remain
exactly whole full entire total single small large short long new old many few several group part kind type form way case point
source collection member write create build construct allow restrict limit bring treat consider obtain produce
yield return store describe state list present appear occur happen arrive enter leave add remove drop exclude
include skip omit ignore avoid join connect link combine merge split divide separate share repeat continue stop run
compare check verify look find see know ask answer question help need want try work go come move change turn set fix
throughout overall main primary final initial original common general usual standard simple basic additional extra
available possible important necessary equal similar close far near high low big wide deep fast slow early late
sort order rank arrange current rest outcome metric measure score people person year time condition anyone someone
minor major exceed text loss slight clear certain particular respective whenever wherever enough level amount degree
seen saw taken took given gave held kept made went gone chosen chose drawn drew left found known knew began begun built sent brought came
""".split())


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


def expand_acronyms(tokens, defined):
    """Tokens for the long form of any abbreviation present in a passage."""
    extra = []
    for token in tokens:
        if token.kind in {"word", "name"}:
            long = defined.get(token.norm) or (_METRIC_NAMES.get(token.norm) if token.text.isupper() else None)
            if long:
                extra.extend(lex(long).tokens)
    return extra


_METRICS = {phrase: name for name, phrases in {
    "mean absolute error": ("mean absolute error", "mae"),
    "root mean squared error": ("root mean squared error", "root mean square error", "rmse"),
    "mean squared error": ("mean squared error", "mean square error", "mse"),
    "mean absolute percentage error": ("mean absolute percentage error", "mape"),
    "r squared": ("r squared", "r2", "coefficient of determination"),
    "accuracy": ("accuracy",), "f1": ("f1", "f1 score", "f measure"), "bleu": ("bleu",), "rouge": ("rouge",),
    "auc": ("auc", "auroc", "area under curve", "area under the curve", "roc auc"), "ndcg": ("ndcg",),
    "mean reciprocal rank": ("mean reciprocal rank", "mrr"), "regret": ("regret",), "makespan": ("makespan",),
    "perplexity": ("perplexity",), "cross entropy": ("cross entropy", "log loss"),
    "log likelihood": ("log likelihood",), "pearson correlation": ("pearson",), "spearman correlation": ("spearman",),
    "kendall correlation": ("kendall",), "word error rate": ("word error rate", "wer"), "error rate": ("error rate",),
    "exact match": ("exact match",), "win rate": ("win rate",), "hit rate": ("hit rate",),
    "intersection over union": ("intersection over union", "iou"), "kl divergence": ("kl divergence",),
    "calibration error": ("calibration error", "ece"), "kappa": ("kappa",), "l2 distance": ("euclidean distance", "squared distance"),
}.items() for phrase in phrases}
_LONGEST_METRIC = max(len(phrase.split()) for phrase in _METRICS)


def metric_names(tokens):
    """Named measures a passage uses, whichever spelling it chose."""
    words = [(token.text.casefold(), index) for index, token in enumerate(tokens) if token.kind != "punct" and token.kind != "number"]
    found, position = set(), 0
    while position < len(words):
        for size in range(_LONGEST_METRIC, 0, -1):
            chosen = " ".join(word for word, _ in words[position:position + size])
            if len(words) - position >= size and chosen in _METRICS:
                found.add(_METRICS[chosen])
                position += size
                break
        else:
            position += 1
    return found


def functions(tokens):
    return {token.norm for token in tokens if token.kind == "function"}


def same_value(draft, source):
    """Whether a source number states the value a draft number claims."""
    claimed = draft.readings if draft.ambiguous else draft.readings[:1]
    if set(claimed) & set(source.readings):
        return True
    if draft.percent != source.percent:
        percent, plain = (draft, source) if draft.percent else (source, draft)
        return any(value / 100 in plain.readings[:1] for value in percent.readings[:1])
    return False


_UNITS = {name: unit for unit, names in {
    "angstrom": "å angstrom angstroms", "nm": "nm nanometer nanometers nanometre nanometres",
    "um": "um μm micrometer micrometers micrometre micrometres micron microns", "mm": "mm millimeter millimeters millimetre millimetres",
    "cm": "cm centimeter centimeters centimetre centimetres", "km": "km kilometer kilometers kilometre kilometres",
    "ns": "ns nanosecond nanoseconds", "us": "us μs microsecond microseconds", "ms": "ms millisecond milliseconds",
    "second": "s sec secs second seconds", "minute": "min mins minute minutes", "hour": "h hr hrs hour hours",
    "day": "day days", "week": "week weeks", "month": "month months", "year": "year years",
    "kb": "kb kilobyte kilobytes", "mb": "mb megabyte megabytes", "gb": "gb gigabyte gigabytes", "tb": "tb terabyte terabytes",
    "ev": "ev", "mev": "mev", "kj": "kj", "kcal": "kcal", "hz": "hz hertz", "khz": "khz", "mhz": "mhz", "ghz": "ghz",
    "pa": "pa", "kpa": "kpa", "mpa": "mpa", "gpa": "gpa", "kelvin": "k kelvin", "celsius": "°c celsius",
    "kw": "kw kilowatt kilowatts", "mw": "mw megawatt megawatts", "gw": "gw gigawatt gigawatts",
    "ppm": "ppm", "ppb": "ppb", "kwh": "kwh kilowatt-hour kilowatt-hours", "mwh": "mwh megawatt-hour megawatt-hours", "gwh": "gwh",
    "gram": "g gram grams", "kg": "kg kilogram kilograms", "mg": "mg milligram milligrams"}.items() for name in names.split()}
_SHORT_UNITS = frozenset({"s", "h", "g", "k", "us", "pa"})
_MOLAR = {"M": "molar", "mM": "millimolar", "µM": "micromolar", "μM": "micromolar", "uM": "micromolar", "nM": "nanomolar",
          "pM": "picomolar"}      # Case matters: mM is a concentration, mm a length.
_DIMENSIONS = [frozenset(names.split()) for names in (
    "ns us ms second minute hour day week month year", "angstrom nm um mm cm km", "kb mb gb tb", "ev mev kj kcal",
    "hz khz mhz ghz", "pa kpa mpa gpa", "kelvin celsius", "gram kg mg", "kw mw gw", "kwh mwh gwh", "molar millimolar micromolar nanomolar picomolar")]


# Exact ratios only: a month has no fixed length, and a "kB" may be 1,000 or 1,024 bytes.
_EXACT = {unit: (family, Decimal(size)) for family, sizes in {
    "time": {"ns": 1, "us": 10 ** 3, "ms": 10 ** 6, "second": 10 ** 9, "minute": 60 * 10 ** 9, "hour": 3600 * 10 ** 9,
             "day": 86400 * 10 ** 9, "week": 604800 * 10 ** 9},
    "length": {"nm": 1, "um": 10 ** 3, "mm": 10 ** 6, "cm": 10 ** 7, "km": 10 ** 12},
    "mass": {"mg": 1, "gram": 10 ** 3, "kg": 10 ** 6}, "frequency": {"hz": 1, "khz": 10 ** 3, "mhz": 10 ** 6, "ghz": 10 ** 9},
    "pressure": {"pa": 1, "kpa": 10 ** 3, "mpa": 10 ** 6, "gpa": 10 ** 9}, "power": {"kw": 1, "mw": 10 ** 3, "gw": 10 ** 6},
    "energy": {"kwh": 1, "mwh": 10 ** 3, "gwh": 10 ** 6}, "share": {"ppb": 1, "ppm": 10 ** 3},
    "amount": {"picomolar": 1, "nanomolar": 10 ** 3, "micromolar": 10 ** 6, "millimolar": 10 ** 9, "molar": 10 ** 12}}.items()
    for unit, size in sizes.items()}


def converted(token, unit):
    """The same quantity in every other exact unit: 60 minutes is 1 hour."""
    family, size = _EXACT.get(unit, (None, None))
    if family is None or token.ambiguous:
        return {}
    return {other: (token.readings[0] * size / scale).normalize() + 0 for other, (kind, scale) in _EXACT.items() if kind == family and other != unit}


def unit_label(unit):
    """A unit as people write it: "MW" and "seconds", not the lookup keys "mw" and "second"."""
    return _WRITTEN.get(unit, unit)


_WRITTEN = {name.lower(): name for name in "KB MB GB TB eV keV meV kJ Hz kHz MHz GHz Pa kPa MPa GPa kW MW GW kWh MWh GWh".split()}
_WRITTEN |= {name: name + "s" for name in "second minute hour day week month year gram angstrom".split()} | {"us": "µs", "um": "µm"}


def spelled_units(text):
    """Units a measure is reported in, as in "latency in microseconds"."""
    return {_UNITS[word] for word in re.findall(r"(?:\bin |\()([a-zμ]{4,})\b", text.casefold()) if word in _UNITS}


def rival_unit(required, written):
    """A different unit of the same dimension where the required one is gone."""
    needed, used = spelled_units(required), spelled_units(written)
    for unit in sorted(needed - used):
        for dimension in _DIMENSIONS:
            others = used & dimension - {unit}
            if unit in dimension and others and not needed & others:
                return unit, sorted(others)[0]
    return None


def unit_of(tokens, index):
    """The physical, time or storage unit written directly after a number."""
    token = tokens[index]
    if token.percent:
        return "percent"
    if token.suffix:
        return _MOLAR.get(token.suffix) if token.suffix in _MOLAR and token.suffix != "M" else _UNITS.get(token.suffix.casefold())
    following = tokens[index + 1] if index + 1 < len(tokens) else None
    if following is None or following.start - token.end > 2:
        return None
    if following.norm == "mu" and index + 2 < len(tokens) and tokens[index + 2].start == following.end:
        joined = "µ" + tokens[index + 2].text                        # "µM" is lexed as two tokens.
        return _MOLAR.get(joined) or _UNITS.get(joined.casefold())
    if following.text in _MOLAR:
        return _MOLAR[following.text]
    name = following.norm if following.norm in {"ppm", "ppb"} else following.text.casefold().rstrip(".")
    if name in _SHORT_UNITS and (following.kind != "word" or following.text not in {"s", "h", "g", "K", "us", "Pa"}):
        return None
    return _UNITS.get(name)


_UPPER = re.compile(r"(?:\b(?:at most|up to|no (?:more|greater|later|longer|higher|larger) than|(?:fewer|less|lower|smaller|shorter|younger|"
                    r"closer|earlier) than|below|under|within|(?:capped|limited) (?:at|to)|maximum(?: of)?|max|not exceed(?:ing)?|"
                    r"never exceed(?:s|ing)?)|≤|<=?)\s*(?:about |approximately |the |a |an )?$", re.I)
_LOWER = re.compile(r"(?:\b(?:at least|no (?:fewer|less|earlier|smaller|lower|shorter) than|(?:more|greater|higher|larger|longer|older|later|"
                    r"farther|further) than|above|over|beyond|exceed(?:s|ing)?|minimum(?: of)?|min)|≥|>=?)\s*(?:about |approximately |the |a |an )?$", re.I)


def limit_of(text, token):
    """"upper" for "at most 100", "lower" for "at least 100", else None."""
    before = same_length_text(text[max(0, token.start - 64):token.start])
    after = same_length_text(text[token.end:token.end + 32])
    for name, pattern, trailing in (("upper", _UPPER, "less|fewer|younger|below|lower|under"),
                                    ("lower", _LOWER, "more|older|above|greater|higher|over|longer")):
        found = pattern.search(before)
        if found and re.search(r"\b(?:no|not|never|none|without|nor|cannot|can['’]t)\b[^.;,]{0,28}$", before[:found.start()], re.I):
            return "lower" if name == "upper" else "upper"     # "no venue with fewer than 5"
        if found or re.match(rf"\s?%?\s*(?:\w+\s+)?or (?:{trailing})\b", after, re.I):
            return name
    return None


_NOT_NEGATION = re.compile(r"\bwhether or not\b|\bor not\b|\bnot only\b|\bnot necessarily\b|\bif not\b|\bno\.\s|"
                           r"\bno (?:more|less|fewer|later|earlier|longer|shorter|greater|smaller|higher|lower|larger) than\b|"
                           r"\bwithout replacement\b|\bnot exceed(?:ing)?\b", re.I)
_DENIES = r"no|not|never|none|nothing|neither|nor|without|cannot|(?:do|does|did|is|are|was|were|must|should|can)n['’]t|zero"
_REMOVES = (r"exclud\w*|reject\w*|omit\w*|skip\w*|ignor\w*|avoid\w*|disabl\w*|drop(?:s|ped|ping)?|remov\w*|discard\w*|except|"
            r"forbid\w*|prohibit\w*|(?:leav\w*|left|throw\w*|thrown|filter\w*) (?:\w+ )?(?:out|away)|instead of|rather than|free of")
_LEFT_ALONE = re.compile(r"\b(?:leav(?:e|es|ing)|left)\s+((?:[^\s.;]+\s+){1,8}?)(?:alone|untouched|unchanged|intact|as (?:is|it is|they are))\b", re.I)
_RULED_OUT = re.compile(r"\b(?:off the table|ruled out|rul(?:e|es|ing) out|out of the question|off[- ]limits)\b", re.I)


def _said_plainly(text):
    """Rewrite idioms that deny something without saying "not"."""
    return _RULED_OUT.sub("not allowed", _LEFT_ALONE.sub(r"do not touch \1", text))


_DENIAL = re.compile(rf"\b(?:{_DENIES})\b", re.I)
_NEGATION = re.compile(rf"\b(?:{_DENIES}|{_REMOVES})\b", re.I)


def denies(text):
    """Whether a passage states a logical "no": "no", "not", "never", "without".

    A condition is not a prohibition: "halve the rate when the error has not
    improved" rules nothing out.
    """
    main = re.split(r"\b(?:when|if|unless|until|while|because|after|before|once)\b", _said_plainly(same_length_text(text)), maxsplit=1, flags=re.I)[0]
    return bool(_DENIAL.search(_NOT_NEGATION.sub(" ", main)))


def is_negated(text):
    """Whether a passage denies, forbids or leaves out what it mentions."""
    return bool(_NEGATION.search(_NOT_NEGATION.sub(" ", _said_plainly(same_length_text(text)))))


def forbidden(text):
    """What a prohibition is about: "spill" in "never spill intervals that ..."."""
    plain = _said_plainly(same_length_text(text))
    match = _DENIAL.search(_NOT_NEGATION.sub(lambda found: " " * len(found.group(0)), plain))
    words = [term(token.norm) for token in lex(plain[match.end():]).tokens if token.kind in {"word", "name"}] if match else []
    return next((word for word in words if word not in _STOP_TERMS and word not in EVERYDAY), None)


_OPPOSITES = [tuple(re.compile(side, re.I) for side in pair) for pair in (
    (r"\bone[- ]?(?:sided|tailed)\b", r"\btwo[- ]?(?:sided|tailed)\b"),
    (r"\bwith replacement\b", r"\bwithout replacement\b"),
    (r"\bmaximi[sz]\w*", r"\bminimi[sz]\w*"),
    (r"\b(?:increas\w*|rais(?:e|es|ed|ing)|ascend\w*|(?:shortest|smallest|lowest) (?:to|first))\b",
     r"(?<!weight )\b(?:decreas\w*|reduc(?:e|es|ed|ing)|descend\w*|decay\w*|(?:longest|largest|highest) (?:to|first))\b"),
    (r"\bhigher\b(?! than)", r"\blower\b(?! than)"), (r"\blarger\b(?! than)", r"\bsmaller\b(?! than)"),
    (r"\bconstant (?:step|learning|rate|schedule)", r"(?<!weight )\b(?:decay|decreas|anneal|shrink)\w*"),
    (r"\b(?:frozen|freez\w*)\b", r"\bfine[- ]?tun\w*"),
    (r"\b(?:first|earliest)\b", r"\b(?:last|latest|final)\b"),
    (r"(?<!at )\b(?:largest|highest|longest|greatest|most)\b", r"(?<!at )\b(?:smallest|lowest|shortest|fewest|least)\b"),
    (r"\b(?:largest|highest|maximum|worst|peak)\b", r"\b(?:average|mean|typical)\b"),
    (r"\b(?:mean|average)\b", r"\bmedian\b"),
    (r"\b(?:keep\w*|kept|retain\w*|includ\w*|count(?:s|ed)? (?:as|toward))\b", rf"\b(?:{_REMOVES})\b"),
    (r"\b(?:at random|randomly|shuffl\w*|random (?:split|order|subset))\b",
     r"\b(?:by time|by date|time[- ]order\w*|in time order|ordered in time|chronolog\w*|temporal\w*|in order)\b"),
    (r"\bbetween[- ](?:participants?|subjects?|groups?)\b", r"\bwithin[- ](?:participants?|subjects?|groups?)\b"),
    (r"\b(?:validation|development set|dev set)\b", r"\btest (?:sets?|data|split)\b"), (r"\btraining (?:sets?|data|split|portion)\b", r"\btest (?:sets?|data|split|portion)\b"),
    (r"\blocal\b", r"\bglobal\b"), (r"\bonline\b", r"\boffline\b"), (r"\bupper\b", r"\blower\b"),
    (r"\bencoder\b", r"\bdecoder\b"), (r"\blinear\w*", r"\b(?:non-?linear|quadratic|logarithmic|cubic)\w*"),
    (r"\buniform\w*", r"\b(?:proportional|weighted by|importance)\b"),
    (r"\blonger than\b", r"\bshorter than\b"), (r"\bolder than\b", r"\byounger than\b"),
    (r"\b(?:furthest|farthest|further|farther)\b", r"\b(?:nearest|closest|nearer|closer)\b"),
    (r"\bbright(?:er|est)\b", r"\b(?:faint|dimm|dark)(?:er|est)\b"), (r"\bhard(?:er|est)\b", r"\beas(?:ier|iest)\b"),
    (r"\b(?:fast|quick)(?:er|est)\b", r"\bslow(?:er|est)\b"), (r"\bheav(?:ier|iest)\b", r"\blight(?:er|est)\b"),
    (r"\b(?:hott|warm)(?:er|est)\b", r"\b(?:cold|cool)(?:er|est)\b"), (r"\bstrong(?:er|est)\b", r"\bweak(?:er|est)\b"),
    (r"\bdeep(?:er|est)\b", r"\bshallow(?:er|est)\b"), (r"\bwid(?:er|est)\b", r"\bnarrow(?:er|est)\b"),
    (r"\b(?:halv(?:e|es|ed|ing)|(?:cut|reduc\w*) in half)\b", r"\bdoubl(?:e|es|ed|ing)\b(?![- ]blind)"),
    (r"\bgeometric\b", r"\b(?:arithmetic|harmonic)\b"), (r"\bpenal(?:ty|ties|i[sz]e[sd]?)\b", r"\bbonus(?:es)?\b"),
    (r"\b(?:enabl\w*|(?:switch|turn|keep|leav)\w* (?:\w+ ){0,4}on)\b(?=\s*(?:[.,;:)]|$|during\b|in\b|for\b|while\b))",
     r"\b(?:disabl\w*|(?:switch|turn)\w* (?:\w+ ){0,4}off)\b"),
    (r"\b(?:(?:more|greater|larger|higher) than|exceeds?|above)\b", r"\b(?:(?:fewer|less|smaller|lower) than|below)\b"))]
_KEPT = next(pair for pair in _OPPOSITES if pair[0].search("keep") and pair[1].search("exclude"))
_FLIPPED = re.compile(r"\b(?:not|never|no|without|n['’]t|cannot|neither|nor)\s+(?:\w+\s+){0,2}$", re.I)
_PREFIXES = ("un", "non", "non-", "in", "im", "ir", "dis", "a", "anti", "anti-", "de")


def _sides(text, pair):
    """Which side of a pair a passage takes, reading "do not discard" as keeping."""
    found = [None, None]
    for side, pattern in enumerate(pair):
        for match in pattern.finditer(text):
            flipped = bool(_FLIPPED.search(text[max(0, match.start() - 32):match.start()]))
            found[side ^ flipped] = found[side ^ flipped] or match.group(0)
    return found


def same_filter(required, written):
    """"At least 0.7 is kept" and "under 0.7 is thrown away" are one rule.

    True when both the limit on a shared number and what happens to the matching
    cases are turned around, so the two reversals cancel.
    """
    wanted, used = _sides(_said_plainly(required), _KEPT), _sides(_said_plainly(written), _KEPT)
    turned = any(wanted[side] and not wanted[1 - side] and used[1 - side] and not used[side] for side in (0, 1))
    if not turned:
        return False
    limits = {}
    for text, side in ((required, 0), (written, 1)):
        for token in lex(text).tokens:
            if token.kind == "number" and limit_of(text, token):
                limits.setdefault(token.readings[0], {}).setdefault(side, limit_of(text, token))
    return any(len(found) == 2 and found[0] != found[1] for found in limits.values())


def opposite_wording(required, written, nearby=""):
    """A pair of opposite terms used where only one of them was required.

    ``nearby`` is the passage around ``written``; the required side appearing
    anywhere in it means the draft states both, which is not a reversal.
    """
    required, written, nearby = (
        _NOT_NEGATION.sub(lambda m: m.group(0) if "replacement" in m.group(0) else " ", _said_plainly(same_length_text(text)))
        for text in (required, written, nearby or written))
    for pair in _OPPOSITES:
        wanted, used = _sides(required, pair), _sides(written, pair)
        for side in (0, 1):
            if wanted[side] and not wanted[1 - side] and used[1 - side] and not _sides(nearby, pair)[side]:
                return wanted[side], used[1 - side]
    about = _opposite_about(required, written, nearby)
    if about:
        return about
    needed = {word for word in re.findall(r"[a-z]{5,}", required.lower())}
    present = set(re.findall(r"[a-z][a-z-]{4,}", nearby.lower()))
    for word in sorted(needed - present):                      # paired / unpaired
        for prefix in _PREFIXES:
            if prefix + word in present:
                return word, prefix + word
    for word in sorted(present - needed):
        for prefix in _PREFIXES:
            if prefix + word in needed and prefix + word not in present and len(word) >= 5:
                return prefix + word, word
    return _changed_modifier(required, written)


# Opposites that only disagree when they are about the same thing.
_ABOUT = [tuple(re.compile(rf"\b(?:{side})\b((?:\s+[\w-]+){{1,6}})", re.I) for side in pair) for pair in (
    ("before", "after"), (r"divid(?:e|es|ed|ing) by", r"multipl(?:y|ies|ied|ying) by"),
    (r"add(?:s|ed|ing)?", r"subtract(?:s|ed|ing)?"))]


def _opposite_about(required, written, nearby):
    """"Before detrending" against "after detrending": one event, the other side."""
    def read(text, pair):
        found = {}
        for side, pattern in enumerate(pair):
            for match in pattern.finditer(text):
                for word in match.group(1).split():
                    if word.lower() not in _STOP:
                        found.setdefault(term(word), {})[side] = match.group(0)[:match.start(1) - match.start(0)]
        return found
    for pair in _ABOUT:
        wanted, used, around = read(required, pair), read(written, pair), read(nearby, pair)
        for about in (about for about in wanted if about in used):
            for side in (0, 1):
                if side in wanted[about] and 1 - side not in wanted[about] and 1 - side in used[about] and side not in around.get(about, {}):
                    return wanted[about][side], used[about][1 - side]
    return None


_FRESH, _SAME = r"new|fresh|different|separate|independent", r"same|shared|single|common|identical|fixed"


def _changed_modifier(required, written):
    """"A new graph each time" against "the same graph", judged on a shared noun."""
    def read(text):
        found = {}
        for side, words in ((0, _FRESH), (1, _SAME)):
            for match in re.finditer(rf"\b({words})((?:\s+[a-z]+){{1,3}})", text, re.I):
                for noun in match.group(2).split():
                    if term(noun) not in EVERYDAY and noun.lower() not in _STOP:
                        found.setdefault(term(noun), [None, None])[side] = match.group(1)
        return found
    wanted, used = read(required), read(written)
    for noun in (noun for noun in wanted if noun in used):  # In text order, so a report never varies between runs.
        for side in (0, 1):
            if wanted[noun][side] and not wanted[noun][1 - side] and used[noun][1 - side] and not used[noun][side]:
                return f"{wanted[noun][side]} {noun}", f"{used[noun][1 - side]} {noun}"
    return None


_ORDERED = [re.compile(pattern, re.I) for pattern in (
    r"\bratio of (?P<a>(?:[\w-]+ ){1,4}?)to (?P<b>(?:[\w-]+ ?){1,4})", r"(?P<a>(?:[\w-]+ ){1,4})divided by (?P<b>(?:[\w-]+ ?){1,4})",
    r"(?P<a>(?:[\w-]+ ){1,4})minus (?P<b>(?:[\w-]+ ?){1,4})", r"(?P<a>(?:[\w-]+ ){1,3})/ (?P<b>(?:[\w-]+ ?){1,3})",
    r"\bfrom (?P<a>(?:[\w-]+ ){1,4}?)to (?P<b>(?:[\w-]+ ?){1,4})")]


def swapped_order(required, written):
    """"Ratio of A to B" in one text and "ratio of B to A" in the other."""
    def read(text):
        return [tuple({term(word) for word in match.group(side).split() if word.lower() not in _STOP} for side in "ab")
                for pattern in _ORDERED for match in pattern.finditer(same_length_text(text))]
    for a, b in read(required):
        for c, d in read(written):
            if a & d and b & c and not a & c:      # Shared nouns ("cases") may sit on both sides.
                return True
    return False


def _companions(text):
    """Numbers and capitalized names, each with the content words in its own part of the sentence."""
    tokens = lex(text).tokens

    def marker(at):
        token = tokens[at]
        opens = at == 0 or tokens[at - 1].kind == "punct" and tokens[at - 1].norm in {".", ":", "?", "!", "-", "*", "•"}
        return token.kind == "number" or token.kind == "name" or (
            token.kind == "word" and token.text[:1].isupper() and len(token.text) > 2 and not opens and token.norm not in _STOP)

    places = {at for at in range(len(tokens)) if marker(at)}
    found = []
    for at in sorted(places):
        words = set()
        for step in (-1, 1):
            i = at + step
            while 0 <= i < len(tokens) and i not in places:
                token = tokens[i]
                named = step < 0 and token.norm == ":"          # "Dim condition: 8 lux" names its value.
                if token.kind == "punct" and token.norm in {",", ";", ".", ":", "(", ")"} and not named or token.norm in {
                        "and", "but", "while", "whereas"}:
                    break
                if token.kind in {"word", "symbol"} and term(token.norm) not in _STOP:
                    words.add(term(token.norm))
                i += step
        found.append((tokens[at], words))
    return found


def swapped_values(required, written):
    """Two values or names that traded places: "50 Hz for the policy, 400 Hz for the controller".

    Judged on words that go with only one of the two in both texts. Returns the
    pair as the draft writes it, or None.
    """
    def same(a, b):
        return same_value(a, b) if a.kind == b.kind == "number" else a.kind != "number" and b.kind != "number" and a.norm == b.norm

    wanted, used = _companions(required), _companions(written)
    for i, (first, near_first) in enumerate(wanted):
        for second, near_second in wanted[i + 1:]:
            if (first.kind == "number") != (second.kind == "number") or same(first, second):
                continue
            ones, twos = ([entry for entry in used if same(entry[0], item)] for item in (first, second))
            if len(ones) != 1 or len(twos) != 1:
                continue
            own, other = near_first - near_second, near_second - near_first
            here, there = ones[0][1] - twos[0][1], twos[0][1] - ones[0][1]
            moved, back = own & there, other & here
            # "80% ... harder, 40% ... easier": everything else may stay in place.
            if moved and back and (not own & here and not other & there or _opposed(moved, back)):
                return ones[0][0].text, twos[0][0].text
    return None


def exchanged(required, written):
    """A word that took another's place in an otherwise matching phrase.

    "Cluster standard errors by school" keeps every word of "cluster standard
    errors by household" except the one that matters. The exchange has to follow
    the same preposition or article and meet the same word, or the end, after it;
    looser matches are mostly honest rewording. Yields (required, written).
    """
    def read(text):
        found = []
        for token in lex(text).tokens:
            if token.kind != "punct":
                found.append((term(token.norm) if token.kind == "word" else token.norm, token.text, token.kind))
            elif token.norm in {".", ";", ":", ","}:
                found.append(("|", token.text, "punct"))
        return found
    left, right = read(required) + [("|", "", "punct")], read(written) + [("|", "", "punct")]
    a, b = [word for word, _, _ in left], [word for word, _, _ in right]
    if len(a) * len(b) > 100_000:           # Alignment is quadratic, and no sentence is this long.
        return
    for kind, i, j, k, m in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if kind != "replace" or not i or not k or j - i > 2 or m - k > 2 or a[i - 1] != b[k - 1] or a[i - 1] not in _LINKS:
            continue
        lost, gained = a[i:j], b[k:m]
        if any(kind not in {"word", "name"} for _, _, kind in left[i:j] + right[k:m]) or any(word in _STOP for word in lost + gained):
            continue
        if a[j] != b[m] or set(lost) & set(b) or all(word in EVERYDAY or word in _STOP_TERMS for word in lost):
            continue
        around = {word for word in a[max(0, i - 6):i] + a[j:j + 4] if word in b and word not in _STOP and word != "|"}
        if len(around) >= 2:
            yield " ".join(text for _, text, _ in left[i:j]), " ".join(text for _, text, _ in right[k:m])


_LINKS = frozenset("a an the by in on at with from for to of per into over under as via using within between against".split())


def _opposed(left, right):
    """Whether two word sets hold the two sides of a known opposite."""
    return any(any(a.search(x) and b.search(y) or b.search(x) and a.search(y) for x in left for y in right) for a, b in _OPPOSITES)


_LIMITING = re.compile(r"\b(?:only|solely|exclusively)\b", re.I)


def drops_only(required, written):
    """A restriction ("training set only") that the other passage no longer states."""
    return bool(_LIMITING.search(required)) and not re.search(
        r"\b(?:only|solely|exclusively|just|alone|never|not|no|except|untouched)\b", written, re.I)


_UNIVERSAL = re.compile(r"\b(?:all|every|each|everyone|whether or not|regardless|any)\b", re.I)


def adds_only(required, written):
    """A new restriction where the source includes every case."""
    limits = re.search(r"\b(?:only|solely|exclusively)\b(?!\s+(?:then|after|once|when|now|later|afterwards?)\b)", written, re.I)
    return bool(_UNIVERSAL.search(required)) and not _LIMITING.search(required) and bool(limits) and not _UNIVERSAL.search(written)


def clauses(text):
    """Split a compound requirement into the separate things it asks for."""
    parts = re.split(r"\s*;\s*|,?\s+(?:and|but|then)\s+(?=[a-z]+\s)", text)
    return [part for part in parts if part.strip()]


def function_calls(text):
    """Explicit applications such as ln(c) or sqrt(t), as (function, argument)."""
    found = set()
    for match in re.finditer(r"\b([A-Za-z]{2,8})\s?\(\s?([A-Za-z]{1,12})(?:_?[A-Za-z0-9]{1,2})?\s?\)", same_length_text(text)):
        name = FUNCTIONS.get(match.group(1).casefold())
        if name:
            found.add((name, match.group(2).casefold()))
    found.update(("sqrt", match.group(1).casefold()) for match in re.finditer(r"√\s?\(?([A-Za-z])\b", text))
    return found


_FRACTIONS = {"half": "0.5", "quarter": "0.25", "fifth": "0.2", "tenth": "0.1"}
_PART = re.compile(r"\b(?:(half)|(?:a|one)[ -](quarter|fifth|tenth))\s+(?:of|are|is|were|was)\b", re.I)
_HALVES = re.compile(r"\b(half)\s[^.;]{1,80}?\band\s+half\b", re.I)
_EVEN = re.compile(r"\b(?:(?:even|equal) (?:split|shares|parts|proportions)|(?:split|divided|shared|assigned|allocated) (?:evenly|equally)|"
                   r"(?:evenly|equally) (?:split|divided|shared|assigned|allocated))\b", re.I)
_AMONG = re.compile(r"\s+(?:between|among|across|into|to)\s+(?:the\s+|all\s+)?(\w+)")


def shares(text):
    """Shares a passage gives in words, as (start, end, value): "half of them", "an even split of A and B", "divided equally among four"."""
    found = [(match.start(), match.end(), Decimal(_FRACTIONS[(match[1] or match[match.lastindex]).lower()]))
             for pattern in (_PART, _HALVES) for match in pattern.finditer(text)]
    for match in _EVEN.finditer(text):
        tail = text[match.end():match.end() + 60]
        among = _AMONG.match(tail)
        word = among[1].lower() if among else ""
        count = int(word) if word.isdecimal() and len(word) < 4 else _NUMBER_WORDS.get(word, 0) or 2 * bool(re.match(r"[^.;,]{1,50}?\band\b", tail))
        if count > 1 and 100 % count == 0:                              # A third has no exact percentage.
            found.append((match.start(), match.end(), Decimal(1) / count))
    return found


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


_CONNECTORS = frozenset({"=", ":", "|", "≈", "≃", "~", "←", "of", "is", "to", "at", "as", "was", "are", "be", "equals",
                         "equal", "set", "fixed", "about", "approximately", "roughly", "around", "exactly", "only"})
_SENTENCE_END = frozenset({".", ";", "?", "!"})
_OPEN = frozenset({"(", "[", "{", '"', "'", "`", "*", "$", "+", "<", ">", "≤", "≥"})


def _binds(token):
    return token.kind == "symbol" or (token.kind in {"word", "function"} and token.norm not in _STOP
                                      and token.norm not in _CONNECTORS and (len(token.norm) > 1 or token.norm.isascii()))


def bindings(tokens, index):
    """Names that a number is attached to, such as {"beta1"} or {"batch siz"}.

    Only local attachment counts: "beta1 = 0.9", "batch size of 256", "0.04 (beta)",
    "90 epochs". A shared sentence alone never binds a value to a parameter. A
    leading "#" marks a counted noun, as in "#epoch".
    """
    return attachments(tokens, index)[0]


def attachments(tokens, index):
    """(all names, explicit names) attached to a number.

    "Simulate 180 days" puts a verb beside a number; "limit = 180" names it. Only
    explicit names can show that two passages disagree about one setting.
    """
    names, explicit, connected = set(), set(), False
    cursor, skipped = index - 1, 0
    while cursor >= 0 and skipped < 7:
        token = tokens[cursor]
        if token.kind == "punct" and token.norm in _SENTENCE_END | {","}:
            break
        if token.kind == "word" and token.norm.endswith("ly") and len(token.norm) > 4:
            cursor, skipped = cursor - 1, skipped + 1       # "is initially 0.1"
            continue
        if token.norm in _CONNECTORS or (token.kind == "punct" and token.norm in _OPEN | {"-"}):
            connected = connected or token.norm in _CONNECTORS
            cursor, skipped = cursor - 1, skipped + 1
            continue
        break
    if cursor >= 0 and _binds(tokens[cursor]) and not (tokens[cursor].kind == "word" and len(tokens[cursor].norm) == 1 and not connected):
        nearest = tokens[cursor]
        if nearest.kind == "symbol":
            name = nearest.norm
        else:
            name = term(nearest.norm)
            previous = tokens[cursor - 1] if cursor else None
            if previous is not None and previous.kind == "word" and previous.norm not in _STOP and previous.norm not in _CONNECTORS and len(previous.norm) > 1:
                name = term(previous.norm) + " " + name
        names.add(name)
        if connected or nearest.kind == "symbol" or name in _PARAMETER_PHRASES:
            explicit.add(name)
    # "with probability 0.04 (beta)"
    if index + 3 < len(tokens) + 1 and [token.norm for token in tokens[index + 1:index + 2]] == ["("]:
        inner = tokens[index + 2:index + 4]
        if len(inner) == 2 and inner[0].kind == "symbol" and inner[1].norm == ")":
            names.add(inner[0].norm)
            explicit.add(inner[0].norm)
    # "90 epochs", "10, 20 and 30 documents", "12 attention heads". Cross a comma
    # only to reach another number: "lr=0.1, momentum=0.9" is two settings.
    cursor = index + 1
    while cursor < len(tokens) and cursor - index <= 12:
        if tokens[cursor].norm in {"%", "}", "]", ")", "`"} or tokens[cursor].kind == "number":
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
    return names, explicit


# Left-bound phrases and counted nouns specific enough that two different values
# in the same paper mean a disagreement rather than two unrelated quantities.
_PARAMETER_PHRASES = frozenset(" ".join(term(part) for part in phrase.split()) for phrase in (
    "learning rate", "step size", "batch size", "weight decay", "hidden size", "hidden dimension", "window size",
    "beam size", "beam width", "kernel size", "embedding size", "embedding dimension", "discount factor",
    "confidence level", "significance level", "sample size", "warmup steps", "random seed", "population size",
    "mutation rate", "damping factor", "time step", "grid size", "mesh size", "burn in", "decay rate", "momentum",
    "dropout", "temperature", "epochs", "iterations", "horizon", "patience", "tolerance", "cutoff", "seed",
    "capacity", "threshold", "radius"))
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


# What follows a label in "Figs. 3a, b and 4" or "Sections 3.1 to 3.4": panel letters, a joining word, the next label.
_PANEL = r"\(?[a-z]\)?(?![A-Za-z0-9])"
_NEXT_LABEL = re.compile(rf"\)?(?:\s?{_PANEL}(?:\s*(?:,|and\s|&|-|to\s)\s*{_PANEL})*)?\s*(?:(?:,\s*(?:and\s+)?|and\s+|&\s*)|(?P<range>-\s*|to\s+|through\s+))"
                         r"\(?(?P<label>[A-Z]?[0-9]{1,3}(?:\.[0-9]{1,3}){0,3})(?=[a-z]?(?![\w%]))\)?")


def _between(first, last):
    """Labels inside a range: 2 for "1 to 3", 3.2 and 3.3 for "3.1 to 3.4"."""
    low, high = (re.fullmatch(r"(.*?)([0-9]+)", label) for label in (first, last))
    if not low or not high or low[1] != high[1] or int(high[2]) - int(low[2]) > 50:
        return []
    return [f"{low[1]}{number}" for number in range(int(low[2]) + 1, int(high[2]))]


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
        position = match.end()
        while match.group("kind").lower().endswith("s") or match.group("kind") == "§":
            more = _NEXT_LABEL.match(clean[position:position + 40])
            if not more:
                break
            label, start, end = _label(kind, more["label"]), position + more.start("label"), position + more.end("label")
            if more["range"]:           # The labels in between are not written anywhere, so they have no text.
                result.extend(Locator(kind, inside, start, start, "") for inside in _between(result[-1].label, label))
            result.append(Locator(kind, label, start, end, text[start:end]))
            position += more.end()
    return result


def intervals(text):
    """Literal intervals such as [-1, 1], as pairs of values."""
    found = set()
    for match in re.finditer(r"[\[(]\s*(-?\s?[0-9.]{1,12})\s*,\s*(-?\s?[0-9.]{1,12})\s*[\])]", same_length_text(text)):
        pair = tuple(_decimal(part.replace(" ", "").rstrip(".")) for part in match.groups())
        if None not in pair and pair[0] < pair[1]:
            found.add(pair)
    return found


def acronyms(text):
    """Long forms a text defines itself, as in "mean absolute error (MAE)"."""
    found = {}
    clean = same_length_text(text)
    for match in re.finditer(r"\(([A-Z][A-Za-z]{1,7}?)s?\)", clean):
        letters = match.group(1).lower()
        words = re.findall(r"[A-Za-z]+", clean[max(0, match.start() - 160):match.start()])
        for size in range(len(letters), len(letters) + 4):
            chosen = words[-size:]
            if len(chosen) != size or chosen[0][0].lower() != letters[0]:
                continue
            position = 0
            for word in chosen:
                if position < len(letters) and word[0].lower() == letters[position]:
                    position += 1
                elif word.lower() not in _STOP:
                    position = -1
                    break
            if position == len(letters):
                found.setdefault(letters, " ".join(chosen).lower())
                break
    return found


def proper_names(tokens, *, familiar=frozenset()):
    """Tokens no paraphrase replaces: BM25, GPT-4, COMET, ManualsMT."""
    found = {}
    for token in tokens:
        if token.kind == "name":
            found.setdefault(token.norm, token.text)
        elif token.kind == "word" and len(token.text) >= 3 and token.text not in familiar and (
                token.text.isupper() or re.search(r"[a-z][A-Z]", token.text)):
            found.setdefault(token.norm, token.text)
    return found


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

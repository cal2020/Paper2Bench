"""Score a submission from a data file instead of new scoring code.

A curator declares what a submission must output, how the result is computed
from it, and which results pass. Formulas are read over a closed set of
operations: nothing in the file is imported, looked up by name or executed.

Every number means what is written: 0.9 is nine tenths, not the nearest binary
fraction. Values are kept as whole numbers over a common denominator, so sums,
products, means and comparisons are exact and rounding can neither create nor
hide a pass. Only dividing by a list, roots, logarithms and exponentials round,
to 34 significant digits.
"""
from __future__ import annotations

import ast
import decimal
import keyword
import math
import operator
import re
from dataclasses import dataclass
from itertools import accumulate, cycle, islice, repeat

from .bundles import BundleError

SCORER = "declared_metrics/v1"
# Limits are counted, never timed, so the same submission always gets the same verdict.
MAX_ITEMS = 1_000_000          # one list
MAX_WORK = 100_000_000         # about 0.1 microseconds each: some ten seconds at worst
MAX_DIGITS = 1 << 14           # bits in one number; any two JSON numbers multiplied need under 5,000
MAX_BITS = 1 << 29             # bits in one intermediate list
MAX_HELD = 400_000_000         # bytes kept by named results
MAX_FORMULA, MAX_DEPTH, MAX_NAMES = 600, 150, 128

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
_FIELDS = {"schema_version", "outputs", "inputs", "data", "formulas", "valid_when", "pass_when", "metric"}
_LIST_RULES = {"type", "length", "min_length", "max_length", "unique", "description"}
_RULES = {"number": _LIST_RULES | {"min", "max", "whole"}, "text": _LIST_RULES | {"choices"}}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.Eq: operator.eq, ast.NotEq: operator.ne}
_PRECISE = decimal.Context(prec=34, rounding=decimal.ROUND_HALF_EVEN, Emax=999999, Emin=-999999,
                           traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow])


class ContractError(BundleError):
    """The submission does not have the declared outputs, so it cannot be scored."""


@dataclass(frozen=True)
class Values:
    """One number or text, or a list of them. A number is ``item / scale``."""
    items: list
    scale: int = 1
    single: bool = False
    text: bool = False
    truth: bool = False         # The result of a comparison: every item is 0 or 1.
    bits: int = 0               # Most bits any item needs, including the denominator.


def _values(items, scale=1, single=False, truth=False):
    return Values(items, scale, single, truth=truth, bits=max(map(int.bit_length, items), default=0) + scale.bit_length())


def _ratio(value, label):
    """The exact fraction a JSON number spells."""
    try:
        valid = type(value) in {int, float} and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise BundleError(f"{label} must be a finite number")
    return (value, 1) if type(value) is int else decimal.Decimal(repr(value)).as_integer_ratio()


def _load(value, label):
    """Turn one JSON value into exact numbers or text."""
    if type(value) is str:
        return Values([value], single=True, text=True)
    if not isinstance(value, list):
        numerator, denominator = _ratio(value, label)
        return _values([numerator], denominator, True)
    if len(value) > MAX_ITEMS:
        raise BundleError(f"{label} holds more than {MAX_ITEMS} items")
    if value and type(value[0]) is str:
        if any(type(item) is not str for item in value):
            raise BundleError(f"{label} mixes text with other values")
        return Values(list(value), text=True)
    ratios = [_ratio(item, label) for item in value]
    scale = math.lcm(*{denominator for _, denominator in ratios})
    return _values([numerator * (scale // denominator) for numerator, denominator in ratios], scale)


def to_number(value):
    """Report an exact result as the nearest JSON number."""
    item, scale = value.items[0], value.scale
    whole = item % scale == 0
    if whole and abs(item // scale) < 1 << 53:
        return item // scale
    try:
        result = item / scale
    except OverflowError as error:
        raise BundleError("Metric overflow") from error
    if result == 0:
        raise BundleError("Metric underflow")
    if whole and decimal.Decimal(repr(result)) != item // scale:
        return item // scale  # A float would change the last digits of this whole number.
    return result


# -- reading a formula ---------------------------------------------------------------

def _literal(node):
    """The number written in a constant such as 3 or -0.5, otherwise None."""
    sign = 1
    if type(node) is ast.UnaryOp and type(node.op) is ast.USub:
        sign, node = -1, node.operand
    if type(node) is ast.Constant and type(node.value) in {int, float}:
        _ratio(node.value, "A number in a formula")
        return sign * node.value
    return None


def parse(text, label="Formula"):
    """Parse one formula and refuse every construct outside the closed set."""
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_FORMULA:
        raise BundleError(f"{label} must be text of at most {MAX_FORMULA} characters")
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, MemoryError, RecursionError) as error:
        raise BundleError(f"{label} is not a readable formula: {text[:80]!r}") from error
    names, queue = set(), [(tree, 0)]
    while queue:
        node, depth = queue.pop()
        kind, children = type(node), []
        if depth > MAX_DEPTH:
            raise BundleError(f"{label} is nested too deeply")
        if kind is ast.Name:
            names.add(node.id)
        elif kind is ast.Constant and (type(node.value) is str or _literal(node) is not None):
            pass
        elif kind is ast.UnaryOp and type(node.op) in {ast.USub, ast.UAdd}:
            children = [node.operand]
        elif kind is ast.BinOp and type(node.op) in {ast.Add, ast.Sub, ast.Mult, ast.Div}:
            children = [node.left, node.right]
        elif kind is ast.BinOp and type(node.op) is ast.Pow:
            power = _literal(node.right)
            if type(power) is not int or not 1 <= power <= 8:
                raise BundleError(f"{label} may only use whole powers from 1 to 8; use sqrt() for a root")
            children = [node.left]
        elif kind is ast.Compare and all(type(op) in _COMPARE for op in node.ops):
            children = [node.left, *node.comparators]
        elif kind is ast.Call and type(node.func) is ast.Name and not node.keywords:
            name = node.func.id
            if name not in _FUNCTIONS:
                raise BundleError(f"{label} uses an unknown operation, {name[:80]}. Known: {', '.join(OPERATIONS)}")
            if len(node.args) != _FUNCTIONS[name][0]:
                raise BundleError(f"{label}: {name}() takes {_FUNCTIONS[name][0]} value(s)")
            children = node.args
        elif kind is ast.List and 1 <= len(node.elts) <= 256 and all(_literal(item) is not None for item in node.elts):
            pass
        elif kind is ast.Subscript:
            children = [node.value]
            if type(node.slice) is ast.Slice:
                bounds = [_literal(item) for item in (node.slice.lower, node.slice.upper) if item is not None]
                if node.slice.step is not None or any(type(item) is not int for item in bounds):
                    raise BundleError(f"{label} may only slice with plain whole numbers")
            elif _literal(node.slice) is None:
                children.append(node.slice)
            elif type(_literal(node.slice)) is not int:
                raise BundleError(f"{label} needs a whole number inside [ ]")
        else:
            raise BundleError(f"{label} uses something other than arithmetic, comparisons and the listed operations")
        queue += [(child, depth + 1) for child in children]
    return tree, frozenset(names)


# -- computing -----------------------------------------------------------------------

class _Calculator:
    def __init__(self, known, positions):
        self.known, self.positions, self.work, self.held = dict(known), positions, 0, 0

    def room(self, count, bits, cost=1):
        """Refuse an operation before it is computed if its result or its cost is too large."""
        self.work += count * (cost + bits // 64 + (bits // 512) ** 2) + 1
        if count > MAX_ITEMS or self.work > MAX_WORK:
            raise BundleError("Scoring formula exceeds the supported amount of work")
        if bits > MAX_DIGITS or count * bits > MAX_BITS:
            raise BundleError("Scoring formula needs more digits than supported")

    def keep(self, name, value):
        """Store a named result; what stays in memory is limited too."""
        self.held += len(value.items) * (40 + value.bits // 8)
        if self.held > MAX_HELD:
            raise BundleError("Scoring formulas hold more data than supported")
        self.known[name] = value

    @staticmethod
    def make(items, scale=1, single=False, truth=False):
        if single and scale != 1:
            shared = math.gcd(items[0], scale)
            items, scale = [items[0] // shared], scale // shared
        return _values(items, scale, single, truth)

    @staticmethod
    def numbers(value):
        if value.text:
            raise BundleError("Text can only be compared with == and !=")
        return value

    def listed(self, value):
        if self.numbers(value).single:
            raise BundleError("This operation needs a list")
        return value

    @staticmethod
    def pairs(a, b):
        if not a.single and not b.single and len(a.items) != len(b.items):
            raise BundleError(f"Lists of different lengths: {len(a.items)} and {len(b.items)}")
        if a.single and b.single:
            return zip(a.items, b.items)
        return zip(repeat(a.items[0]) if a.single else a.items, repeat(b.items[0]) if b.single else b.items)

    @staticmethod
    def count(a, b):
        return len(b.items) if a.single else len(a.items)

    def aligned(self, a, b):
        """Pairs over one shared denominator."""
        self.numbers(a), self.numbers(b)
        scale = math.lcm(a.scale, b.scale)
        self.room(self.count(a, b), max(value.bits + (scale // value.scale).bit_length() + scale.bit_length() for value in (a, b)), 2)
        a, b = (value if value.scale == scale else
                Values([item * (scale // value.scale) for item in value.items], scale, value.single) for value in (a, b))
        return self.pairs(a, b), scale

    def read(self, node):
        kind = type(node)
        if kind is ast.Name:
            return self.known[node.id]
        if kind is ast.Constant:
            return _load(node.value, "Number")
        if kind is ast.List:
            return _load([_literal(item) for item in node.elts], "List")
        if kind is ast.UnaryOp:
            value = self.numbers(self.read(node.operand))
            return value if type(node.op) is ast.UAdd else self.each(value, operator.neg)
        if kind is ast.Compare:
            return self.compare(node)
        if kind is ast.Subscript:
            return self.select(node)
        if kind is ast.Call:
            return _FUNCTIONS[node.func.id][1](self, *[self.read(item) for item in node.args])
        a = self.numbers(self.read(node.left))
        if type(node.op) is ast.Pow:
            result = a
            for _ in range(_literal(node.right) - 1):
                result = self.multiply(result, a)
            return result
        b = self.numbers(self.read(node.right))
        if type(node.op) is ast.Mult:
            return self.multiply(a, b)
        if type(node.op) is ast.Div:
            return self.divide(a, b)
        return self.combine(a, b, operator.add if type(node.op) is ast.Add else operator.sub)

    def each(self, value, function):
        self.room(len(self.numbers(value).items), value.bits)
        return self.make(list(map(function, value.items)), value.scale, value.single)

    def combine(self, a, b, function):
        pairs, scale = self.aligned(a, b)
        return self.make([function(x, y) for x, y in pairs], scale, a.single and b.single)

    def multiply(self, a, b):
        self.room(self.count(a, b), a.bits + b.bits)
        return self.make([x * y for x, y in self.pairs(a, b)], a.scale * b.scale, a.single and b.single, a.truth and b.truth)

    def divide(self, a, b):
        if 0 in b.items:
            raise BundleError("Division by zero in a scoring formula")
        self.room(self.count(a, b), a.bits + b.bits)
        if not b.single:
            return self.rounded([(x * b.scale, y * a.scale) for x, y in self.pairs(a, b)], _PRECISE.divide, 0, False)
        divisor = b.items[0]  # Exact: the divisor joins the common denominator.
        sign = -1 if divisor < 0 else 1
        return self.make([sign * item * b.scale for item in a.items], a.scale * abs(divisor), a.single)

    def compare(self, node):
        left, combined = self.read(node.left), None
        for op, right_node in zip(node.ops, node.comparators):
            right, function = self.read(right_node), _COMPARE[type(op)]
            if left.text != right.text:
                raise BundleError("Text is compared with numbers; write both sides as text or both as numbers")
            if left.text and right.text and type(op) in {ast.Eq, ast.NotEq}:
                self.room(self.count(left, right), 1)
                pairs = self.pairs(left, right)
            else:
                pairs, _ = self.aligned(left, right)
            result = self.make([int(function(x, y)) for x, y in pairs], 1, left.single and right.single, True)
            combined = result if combined is None else self.multiply(combined, result)
            left = right
        return combined

    def select(self, node):
        value = self.read(node.value)
        if value.single:
            raise BundleError("Only a list can be used with [ ]")
        self.room(len(value.items), value.bits, 3)
        single, position = False, _literal(node.slice)
        if type(node.slice) is ast.Slice:
            lower, upper = (None if item is None else _literal(item) for item in (node.slice.lower, node.slice.upper))
            chosen = value.items[lower:upper]
            if not chosen:
                raise BundleError("A slice selects nothing")
        elif position is not None:
            if not -len(value.items) <= position < len(value.items):
                raise BundleError("A position is outside its list")
            chosen, single = [value.items[position]], True
        else:
            where = self.numbers(self.read(node.slice))
            if where.truth and not where.single:
                chosen = [item for item, keep in self.pairs(value, where) if keep]
            else:
                # A computed 0/1 flag would be read as positions 0 and 1, and -1 would
                # let two different numbers name one item. Refuse both.
                if type(node.slice) is not ast.Name or node.slice.id not in self.positions:
                    raise BundleError("Inside [ ] use a comparison, or an output, input or reference list of positions")
                if any(item % where.scale or not 0 <= item // where.scale < len(value.items) for item in where.items):
                    raise BundleError("A position is outside its list")
                if len(set(where.items)) != len(where.items):
                    raise BundleError("Positions repeat; to select by a flag, compare it, as in values[flag == 1]")
                chosen, single = [value.items[item // where.scale] for item in where.items], where.single
        return Values(chosen, single=single, text=True) if value.text else self.make(chosen, value.scale, single)

    def rounded(self, rows, function, cost, single):
        """Apply an operation whose result has no exact form. Each row is a numerator and a denominator."""
        self.room(len(rows), 1, 40 + cost)
        try:
            results = [function(decimal.Decimal(x), decimal.Decimal(y)) for x, y in rows]
        except decimal.DecimalException as error:
            raise BundleError("A division, root, logarithm or exponential is undefined or out of range") from error
        exponents = [result.as_tuple().exponent for result in results if result]
        low, high = min(exponents, default=0), max(exponents, default=0)
        self.room(len(rows), 4 * (high - min(low, 0) + 34) + 4 * max(-low, 0))
        ratios = [result.as_integer_ratio() for result in results]
        scale = math.lcm(*{denominator for _, denominator in ratios})
        return self.make([numerator * (scale // denominator) for numerator, denominator in ratios], scale, single)

    def apply(self, value, function, cost):
        rows = [(item, value.scale) for item in self.numbers(value).items]
        return self.rounded(rows, lambda x, y: function(_PRECISE.divide(x, y)), cost, value.single)

    def reduce(self, value, function, divisor=1):
        if not self.listed(value).items and function is not sum or not divisor:
            raise BundleError("An empty list has no mean, median, minimum or maximum")
        self.room(len(value.items), value.bits + 21 + divisor.bit_length())
        return self.make([function(value.items)], value.scale * divisor, True)

    def middle(self, value):
        half = len(value.items) // 2
        self.room(len(value.items), value.bits, 5)
        return self.reduce(value, lambda items: (lambda ordered: ordered[half] + ordered[-1 - half])(sorted(items)), 2)

    def ranks(self, value):
        """Positions in sorted order from 1; equal values share their average."""
        items = self.listed(value).items
        self.room(len(items), value.bits, 12)
        order = sorted(range(len(items)), key=items.__getitem__)
        ranks, start = [0] * len(order), 0
        while start < len(order):
            stop = start
            while stop + 1 < len(order) and items[order[stop + 1]] == items[order[start]]:
                stop += 1
            for position in range(start, stop + 1):
                ranks[order[position]] = start + stop + 2
            start = stop + 1
        return self.make(ranks, 2)

    def totals(self, value):
        self.room(len(self.listed(value).items), value.bits + 20)
        return self.make(list(accumulate(value.items)), value.scale)

    def cycled(self, value, length):
        count = self.numbers(length).items[0] // length.scale if length.items else 0
        if not length.single or length.items[0] % length.scale or not 1 <= count <= MAX_ITEMS or not self.listed(value).items:
            raise BundleError(f"cycle() needs a list and one whole length from 1 to {MAX_ITEMS}")
        self.room(count, value.bits)
        return self.make(list(islice(cycle(value.items), count)), value.scale)


def _logarithm(value):
    if value <= 0:
        raise BundleError("Logarithm of zero or a negative number")
    return _PRECISE.ln(value)


_FUNCTIONS = {
    "abs": (1, lambda c, v: c.each(v, abs)),
    "count": (1, lambda c, v: c.make([len(v.items)], 1, True)),
    "cycle": (2, lambda c, v, length: c.cycled(v, length)),
    "exp": (1, lambda c, v: c.apply(v, _PRECISE.exp, 100)),
    "larger": (2, lambda c, a, b: c.combine(a, b, max)),
    "log": (1, lambda c, v: c.apply(v, _logarithm, 300)),
    "max": (1, lambda c, v: c.reduce(v, max)),
    "mean": (1, lambda c, v: c.reduce(v, sum, len(v.items))),
    "median": (1, lambda c, v: c.middle(v)),
    "min": (1, lambda c, v: c.reduce(v, min)),
    "rank": (1, lambda c, v: c.ranks(v)),
    "running_sum": (1, lambda c, v: c.totals(v)),
    "smaller": (2, lambda c, a, b: c.combine(a, b, min)),
    "sqrt": (1, lambda c, v: c.apply(v, _PRECISE.sqrt, 0)),
    "sum": (1, lambda c, v: c.reduce(v, sum)),
}
OPERATIONS = tuple(_FUNCTIONS)


# -- the declaration -----------------------------------------------------------------

@dataclass(frozen=True)
class Declaration:
    """A checked scoring file: every name resolves and every output is used."""
    outputs: dict
    inputs: tuple
    data: dict
    formulas: dict              # In an order where each formula only needs earlier ones.
    needs: dict                 # Formula name to every name it depends on, directly or not.
    rules: dict                 # valid_when and pass_when to (tree, names it depends on).
    metric: dict


def _names(value, label, *, required=False):
    if value is None and not required:
        return {}
    if not isinstance(value, dict) or len(value) > MAX_NAMES or (required and not value):
        raise BundleError(f"{label} must map names to values")
    for name in value:
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name in _FUNCTIONS:
            raise BundleError(f"{label} has an unusable name: {str(name)[:80]!r}")
    return value


def _output_rule(name, rule):
    label = f"Output {name}"
    if not isinstance(rule, dict) or rule.get("type", "number") not in ("number", "text"):
        raise BundleError(f"{label} must describe numbers or text")
    kind = rule.get("type", "number")
    if set(rule) - _RULES[kind]:
        raise BundleError(f"{label} has unsupported rules: {', '.join(sorted(map(str, set(rule) - _RULES[kind])))[:200]}")
    for key in ("whole", "unique"):
        if type(rule.get(key, False)) is not bool:
            raise BundleError(f"{label}: {key} must be true or false")
    if not isinstance(rule.get("description", ""), str) or len(rule.get("description", "")) > 2000:
        raise BundleError(f"{label}: description must be short text")
    if "length" in rule and {"min_length", "max_length"} & set(rule) or "min_length" in rule and "max_length" not in rule:
        raise BundleError(f"{label}: use length, or max_length with an optional min_length")
    for key, lowest in (("length", 1), ("min_length", 0), ("max_length", 1)):
        value = rule.get(key, 1)
        if key == "length" and isinstance(value, str):
            continue
        if type(value) is not int or not lowest <= value <= MAX_ITEMS:
            raise BundleError(f"{label}: {key} must be a whole number from {lowest} to {MAX_ITEMS}")
    if rule.get("min_length", 1) > rule.get("max_length", MAX_ITEMS):
        raise BundleError(f"{label}: min_length is above max_length")
    if rule.get("unique") and not {"length", "max_length"} & set(rule):
        raise BundleError(f"{label}: only a list can be unique")
    for key in {"min", "max"} & set(rule):
        _ratio(rule[key], f"{label}: {key}")
    if "min" in rule and "max" in rule and rule["min"] > rule["max"]:
        raise BundleError(f"{label}: min is above max")
    choices = rule.get("choices", [""])
    if (not isinstance(choices, list) or not 1 <= len(choices) <= 4096
            or any(type(item) is not str for item in choices) or len(set(choices)) != len(choices)):
        raise BundleError(f"{label}: choices must be different texts")
    return dict(rule, type=kind)


def read_declaration(reference):
    """Check everything that can be checked before any submission exists."""
    if (not isinstance(reference, dict) or set(reference) - _FIELDS
            or type(reference.get("schema_version")) is not int or reference["schema_version"] != 1):
        raise BundleError("Unsupported scoring declaration")
    outputs = {name: _output_rule(name, rule) for name, rule in _names(reference.get("outputs"), "outputs", required=True).items()}
    inputs = reference.get("inputs", [])
    if not isinstance(inputs, list) or any(not isinstance(name, str) for name in inputs) or len(set(inputs)) != len(inputs):
        raise BundleError("inputs must list the public input fields that formulas use")
    _names(dict.fromkeys(inputs), "inputs")
    data = {name: _load(value, f"Reference value {name}") for name, value in _names(reference.get("data"), "data").items()}
    texts = _names(reference.get("formulas"), "formulas")
    names = [*outputs, *inputs, *data, *texts]
    if len(set(names)) != len(names):
        raise BundleError("Every output, input, reference value and formula needs its own name")

    def read(text, label):
        reserved = [name for name in names if keyword.iskeyword(name) and isinstance(text, str) and re.search(rf"\b{name}\b", text)]
        if reserved:
            raise BundleError(f"{label} uses {reserved[0]}, a word formulas cannot use as a name; rename it")
        tree, used = parse(text, label)
        if used - set(names):
            raise BundleError(f"{label} uses an undeclared name: {', '.join(sorted(used - set(names)))[:200]}")
        return tree, used

    waiting = {name: read(text, f"Formula {name}") for name, text in texts.items()}
    formulas, needs = {}, {}
    while waiting:
        ready = [name for name, (_, used) in waiting.items() if not used & set(waiting)]
        if not ready:
            raise BundleError(f"Formulas depend on each other in a circle: {', '.join(sorted(waiting))[:200]}")
        for name in ready:
            formulas[name], used = waiting.pop(name)
            needs[name] = used.union(*(needs[item] for item in used if item in needs))

    def reach(used):
        return used.union(*(needs[item] for item in used if item in needs))

    rules = {}
    for key in ("valid_when", "pass_when"):
        conditions = reference.get(key, [])
        if not isinstance(conditions, list) or len(conditions) > MAX_NAMES or (key == "pass_when" and not conditions):
            raise BundleError(f"{key} must list conditions")
        rules[key] = []
        for position, text in enumerate(conditions, 1):
            tree, used = read(text, f"{key} {position}")
            if type(tree) is not ast.Compare:
                raise BundleError(f"{key} {position} must be a comparison, such as error <= 0.1")
            if not reach(used) & set(outputs):
                raise BundleError(f"{key} {position} never looks at the submission")
            rules[key].append((tree, reach(used)))
    ignored = set(outputs).difference(*(used for key in rules for _, used in rules[key]))
    if ignored:
        raise BundleError(f"No condition depends on output {', '.join(sorted(ignored))}; check it or stop asking for it")
    for name, rule in outputs.items():
        if isinstance(rule.get("length"), str) and (rule["length"] not in {*inputs, *data} or rule["length"] in data and data[rule["length"]].single):
            raise BundleError(f"Output {name}: length must name an input or reference list")
    metric = reference.get("metric")
    if (not isinstance(metric, dict) or set(metric) - {"name", "id", "units", "samples"}
            or not isinstance(metric.get("name"), str) or metric["name"] not in {*formulas, *outputs}):
        raise BundleError("metric must name the formula or output to report")
    metric = {"id": metric["name"], "samples": None, **metric}
    if not isinstance(metric["id"], str) or not _ID.fullmatch(metric["id"]):
        raise BundleError("metric id must be a short identifier")
    if not isinstance(metric.get("units"), str) or not 1 <= len(metric["units"].strip()) <= 200:
        raise BundleError("metric needs its units")
    if metric["samples"] is not None and (not isinstance(metric["samples"], str) or metric["samples"] not in {*outputs, *inputs, *data}):
        raise BundleError("metric samples must name the list whose items were measured")
    if not any(metric["name"] in used for _, used in rules["pass_when"]):
        raise BundleError("The reported metric must take part in pass_when")
    return Declaration(outputs, tuple(inputs), data, formulas, needs, rules, metric)


# -- the submission ------------------------------------------------------------------

def _length(rule, lists):
    """Lowest and highest allowed length, or None for an output that is one value."""
    if "length" not in rule:
        return (rule.get("min_length", 1), rule["max_length"]) if "max_length" in rule else None
    length = rule["length"]
    if isinstance(length, str):
        if lists[length].single:
            raise BundleError(f"length must name a list; {length} is one value")
        length = len(lists[length].items)
    return length, length


def _lists(declaration, inputs):
    missing = [name for name in declaration.inputs if name not in inputs]
    if missing:
        raise BundleError(f"Task inputs lack {', '.join(missing)}")
    return {**declaration.data, **{name: _load(inputs[name], f"Input {name}") for name in declaration.inputs}}


def output_contract(declaration, inputs):
    """What a tested agent may know: the shape of its answer, never how it is judged."""
    lists, contract = _lists(declaration, inputs), {}
    for name, rule in declaration.outputs.items():
        shape = _length(rule, lists)
        entry = {"type": rule["type"] if shape is None else "list of " + {"number": "numbers", "text": "texts"}[rule["type"]]}
        if shape:
            entry.update({"length": shape[0]} if shape[0] == shape[1] else {"min_length": shape[0], "max_length": shape[1]})
        entry.update({key: rule[key] for key in ("min", "max", "whole", "unique", "choices", "description") if key in rule})
        contract[name] = entry
    return contract


def _read_output(name, rule, predictions, lists):
    label, shape = f"Output {name}", _length(rule, lists)
    if name not in predictions:
        raise ContractError(f"{label} is missing")
    raw = predictions[name]
    if isinstance(raw, list) != (shape is not None):
        raise ContractError(f"{label} must be " + ("a list" if shape else "one value"))
    if shape and not shape[0] <= len(raw) <= shape[1]:
        raise ContractError(f"{label} has {len(raw)} items; expected {shape[0]}" + (f" to {shape[1]}" if shape[1] != shape[0] else ""))
    try:
        value = _load(raw, label)
    except BundleError as error:
        raise ContractError(str(error)) from error
    if value.items and value.text != (rule["type"] == "text"):
        raise ContractError(f"{label} must hold {'text' if rule['type'] == 'text' else 'numbers'}")
    if rule.get("whole") and any(item % value.scale for item in value.items):
        raise ContractError(f"{label} must hold whole numbers")
    if rule.get("unique") and len(set(value.items)) != len(value.items):
        raise ContractError(f"{label} repeats a value")
    if "choices" in rule and not set(value.items) <= set(rule["choices"]):
        raise ContractError(f"{label} holds a value that is not one of the choices")
    for key, outside, extreme in (("min", operator.lt, min), ("max", operator.gt, max)):
        if key in rule and value.items:
            numerator, denominator = _ratio(rule[key], key)
            if outside(extreme(value.items) * denominator, numerator * value.scale):
                raise ContractError(f"{label} is outside its allowed range")
    return Values([], text=True) if not value.items and rule["type"] == "text" else value


def score_declared(inputs, predictions, reference):
    """Recompute the declared metric from raw outputs and apply the frozen rules.

    A submission that breaks the output contract cannot be scored and raises.
    Conditions are reported by position, so a report never quotes hidden values.
    """
    declaration = reference if isinstance(reference, Declaration) else read_declaration(reference)
    lists = _lists(declaration, inputs)
    outputs = {name: _read_output(name, rule, predictions, lists) for name, rule in declaration.outputs.items()}
    calculator = _Calculator({**lists, **outputs}, {*lists, *outputs})
    checks = []

    def compute(tree, place):
        try:
            return calculator.read(tree)
        except BundleError as error:
            raise BundleError(f"{error} ({place})") from error

    def prepare(needed):
        for name, tree in declaration.formulas.items():
            if name in needed and name not in calculator.known:
                calculator.keep(name, compute(tree, f"formula {name}"))

    def judge(key):
        for position, (tree, needed) in enumerate(declaration.rules[key], 1):
            prepare(needed)
            result = compute(tree, f"{key} {position}")
            if not result.single:
                raise BundleError(f"{key} {position} compares a whole list; use max(), min() or mean()")
            checks.append({"condition": f"{key} {position}", "holds": bool(result.items[0])})

    judge("valid_when")
    valid = all(item["holds"] for item in checks)
    metric, value, samples = declaration.metric, None, 1
    try:
        prepare(declaration.needs.get(metric["name"], frozenset()) | {metric["name"]})
        measured = calculator.numbers(calculator.known[metric["name"]])
        if not measured.single:
            raise BundleError("The reported metric must be one number")
        value = to_number(measured)
        judge("pass_when")
    except BundleError:
        if valid:
            raise  # An invalid observation already failed, whether or not it can be measured.
    if metric["samples"] is not None:
        samples = len(calculator.known[metric["samples"]].items)
    passed = valid and all(item["holds"] for item in checks)
    measurements = {}
    for name in declaration.formulas:
        known = calculator.known.get(name)
        if known is not None and known.single and not known.text and declaration.needs[name] & set(outputs):
            try:
                measurements[name] = to_number(known)
            except BundleError:
                measurements[name] = None  # Exact, but beyond the range of a JSON number.
    return {"verdict": "pass" if passed else "fail", "metric": metric["id"], "value": value, "units": metric["units"],
            "samples": samples, "authority": "trusted_recomputation", "observation_valid": valid,
            "failure_reason": None if passed else "pass_rule_not_met" if valid else "invalid_observation",
            "checks": checks, "measurements": measurements}

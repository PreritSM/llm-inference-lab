"""JSON Schema (as Pydantic emits it) → a byte-level context-free grammar (DECISIONS 25, 40, 41).

The grammar is hybrid. CFG rules carry the structure; four built-in terminals cover the lexical parts
that would be huge as plain rules (`STR(200)` alone would need ~200):

    Lit(b)       exact bytes, e.g. b'{"name":'         Str(n)   a JSON string of at most n code points
    LitSet({..}) one of several exact byte strings     Int      -?(0|[1-9][0-9]*)
                 (Literal / Enum / bool)                Num      Int, then optional .digits and exponent

What each schema construct becomes (output is compact JSON, every property in a fixed order):

    object        one sequence: '{"a":' A ',"b":' B '}'          (no choice to make)
    $ref          a reference to the rule for that $defs entry   (this is how recursion works)
    anyOf         one alternative per branch: A | 'null'
    list[T]       L → '[' R    R → ']' | T M    M → ']' | ',' T M

The grammar must be LL(1) at the byte level: wherever a rule has alternatives, the first byte picks one
(FIRST/FIRST check), and a variable-length terminal must never be able to continue with a byte that could
also start whatever follows it (FIRST/FOLLOW check). Both are checked here, and violations raise
`GrammarError`, so the recogniser in `gcd.pda` never has to guess or backtrack.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

# --- symbols -----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Lit:
    data: bytes

    def __post_init__(self):
        if not self.data:
            raise ValueError("empty literal")


@dataclass(frozen=True, slots=True)
class LitSet:
    options: tuple[bytes, ...]  # sorted, distinct, non-empty


@dataclass(frozen=True, slots=True)
class Str:
    max_len: int | None  # code points, counted like JSON Schema maxLength; None = unbounded


@dataclass(frozen=True, slots=True)
class Int:
    pass


@dataclass(frozen=True, slots=True)
class Num:
    pass


@dataclass(frozen=True, slots=True)
class Ref:
    name: str


Terminal = Lit | LitSet | Str | Int | Num
Symbol = Terminal | Ref
Seq = tuple[Symbol, ...]

DIGITS = frozenset(b"0123456789")
NUMBER_START = DIGITS | {ord("-")}


class GrammarError(ValueError):
    """The grammar is not LL(1) at the byte level, or references an undefined rule."""


class UnsupportedSchema(ValueError):
    """The schema uses a keyword this compiler does not handle (out of scope, PLAN §9)."""


# --- the grammar -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Grammar:
    """Rules plus the LL(1) tables the recogniser needs. Build with `Grammar.build` or `compile_schema`."""

    rules: dict[str, tuple[Seq, ...]]  # rule name → alternatives (each a non-empty sequence)
    start: str
    objects: frozenset[str]  # rules that are JSON objects; the depth cap counts these
    first: dict[str, frozenset[int]] = field(repr=False)  # rule → bytes that can start it
    dispatch: dict[str, dict[int, int]] = field(repr=False)  # rule → first byte → alternative index

    @classmethod
    def build(cls, rules: dict[str, tuple[Seq, ...]], start: str, objects: frozenset[str] = frozenset()):
        """Check the rules (refs defined, LL(1)) and precompute FIRST sets and the dispatch table."""
        for name, alts in rules.items():
            if not alts or any(not seq for seq in alts):
                raise GrammarError(f"rule {name!r} has no alternatives or an empty one")
            for seq in alts:
                for sym in seq:
                    if isinstance(sym, Ref) and sym.name not in rules:
                        raise GrammarError(f"rule {name!r} references undefined rule {sym.name!r}")
        if start not in rules:
            raise GrammarError(f"start rule {start!r} is not defined")

        first = _first_sets(rules)
        dispatch: dict[str, dict[int, int]] = {}
        for name, alts in rules.items():
            table: dict[int, int] = {}
            for i, seq in enumerate(alts):
                for b in _first_of(seq[0], first):
                    if b in table:
                        raise GrammarError(
                            f"rule {name!r}: alternatives {table[b]} and {i} can both start with "
                            f"{bytes([b])!r} (FIRST/FIRST conflict)"
                        )
                    table[b] = i
            dispatch[name] = table

        _check_follow(rules, start, first)
        return cls(rules=rules, start=start, objects=objects, first=first, dispatch=dispatch)

    def __str__(self) -> str:
        """EBNF-ish listing, start rule first. For READMEs, debugging and golden tests."""
        names = [self.start] + sorted(n for n in self.rules if n != self.start)
        width = max(len(n) for n in names)
        lines = []
        for n in names:
            alts = " | ".join(" ".join(_fmt(s) for s in seq) for seq in self.rules[n])
            lines.append(f"{n:<{width}} → {alts}")
        return "\n".join(lines)


def _fmt(sym: Symbol) -> str:
    match sym:
        case Lit(data):
            return "'" + data.decode("utf-8", "backslashreplace") + "'"
        case LitSet(options):
            return "(" + " | ".join(_fmt(Lit(o)) for o in options) + ")"
        case Str(n):
            return f"STR({n})" if n is not None else "STR"
        case Int():
            return "INT"
        case Num():
            return "NUMBER"
        case Ref(name):
            return name
    raise TypeError(sym)


# --- LL(1) analysis ----------------------------------------------------------------------------------


def _first_of(sym: Symbol, first: dict[str, frozenset[int]]) -> frozenset[int]:
    match sym:
        case Lit(data):
            return frozenset({data[0]})
        case LitSet(options):
            return frozenset(o[0] for o in options)
        case Str():
            return frozenset({ord('"')})
        case Int() | Num():
            return NUMBER_START
        case Ref(name):
            return first[name]
    raise TypeError(sym)


def _first_sets(rules: dict[str, tuple[Seq, ...]]) -> dict[str, frozenset[int]]:
    """Fixed point. No symbol matches the empty string, so FIRST(seq) = FIRST(seq[0])."""
    first = {n: frozenset() for n in rules}
    changed = True
    while changed:
        changed = False
        for name, alts in rules.items():
            new = frozenset().union(*(_first_of(seq[0], first) for seq in alts))
            if new != first[name]:
                first[name], changed = new, True
    return first


def _extension_bytes(sym: Terminal) -> frozenset[int]:
    """Bytes a terminal may consume *after* it could already have ended (empty if self-delimiting)."""
    match sym:
        case Int():
            return DIGITS
        case Num():
            return DIGITS | frozenset(b".eE+-")
        case LitSet(options):
            # "1" and "12" in one set: after "1" the terminal may end or continue with "2".
            return frozenset(
                o[len(p)] for p in options for o in options if len(o) > len(p) and o.startswith(p)
            )
    return frozenset()  # Lit and Str end at a fixed point (Str at its closing quote)


END = -1  # FOLLOW marker for end of input


def _check_follow(rules: dict[str, tuple[Seq, ...]], start: str, first: dict[str, frozenset[int]]):
    """A terminal that may end-or-continue must not share a byte with what can follow it."""
    follow = {n: set() for n in rules}
    follow[start].add(END)
    changed = True
    while changed:
        changed = False
        for name, alts in rules.items():
            for seq in alts:
                for i, sym in enumerate(seq):
                    if not isinstance(sym, Ref):
                        continue
                    nxt = _first_of(seq[i + 1], first) if i + 1 < len(seq) else follow[name]
                    if not nxt <= follow[sym.name]:
                        follow[sym.name] |= nxt
                        changed = True

    for name, alts in rules.items():
        for seq in alts:
            for i, sym in enumerate(seq):
                if isinstance(sym, Ref):
                    continue
                ext = _extension_bytes(sym)
                nxt = _first_of(seq[i + 1], first) if i + 1 < len(seq) else follow[name]
                clash = ext & nxt
                if clash:
                    raise GrammarError(
                        f"rule {name!r}: {_fmt(sym)} can continue with {bytes(sorted(clash))!r}, "
                        "which can also follow it (FIRST/FOLLOW conflict)"
                    )


# --- schema → grammar --------------------------------------------------------------------------------

# Keywords that only annotate; they never change what is valid.
_ANNOTATIONS = {"title", "description", "default", "examples", "$schema", "$id", "$comment"}
_SUPPORTED = _ANNOTATIONS | {
    "type", "properties", "required", "additionalProperties", "items", "anyOf", "enum", "const",
    "$ref", "$defs", "maxLength",
}


def _json_bytes(value) -> bytes:
    """How a JSON value appears in compact output (UTF-8, no ASCII escaping, like `model_dump_json`)."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()


class _Compiler:
    def __init__(self, root: dict):
        self.defs = root.get("$defs", {})
        self.rules: dict[str, tuple[Seq, ...]] = {}
        self.objects: set[str] = set()
        self.pending: set[str] = set()  # $defs being compiled

    def add_rule(self, name: str, alts: tuple[Seq, ...]) -> Ref:
        if name in self.rules:
            raise GrammarError(f"duplicate rule name {name!r}")
        self.rules[name] = tuple(_merge_lits(seq) for seq in alts)
        return Ref(name)

    def ref(self, pointer: str) -> Ref:
        prefix = "#/$defs/"
        if not pointer.startswith(prefix) or pointer.removeprefix(prefix) not in self.defs:
            raise UnsupportedSchema(f"$ref {pointer!r}: only local #/$defs/<name> refs are supported")
        name = pointer.removeprefix(prefix)
        if name not in self.rules and name not in self.pending:
            self.pending.add(name)  # a recursive $ref inside the body just returns Ref(name)
            sym = self.symbol(self.defs[name], name)
            self.pending.discard(name)
            if sym != Ref(name):  # objects/arrays/anyOf already made the rule under this name
                self.add_rule(name, ((sym,),))
        return Ref(name)

    def symbol(self, node: dict, hint: str) -> Symbol:
        """The symbol matching `node`. Named compound nodes become rules called `hint`."""
        unknown = set(node) - _SUPPORTED
        if unknown:
            raise UnsupportedSchema(f"{hint}: unsupported keyword(s) {sorted(unknown)}")
        if "$ref" in node:
            if set(node) - _ANNOTATIONS - {"$ref"}:
                raise UnsupportedSchema(f"{hint}: $ref with sibling constraints")
            return self.ref(node["$ref"])
        if "anyOf" in node:
            alts = tuple((self.symbol(b, f"{hint}|{i}"),) for i, b in enumerate(node["anyOf"]))
            return self.add_rule(hint, alts)
        if "const" in node:
            return Lit(_json_bytes(node["const"]))
        if "enum" in node:
            options = tuple(sorted({_json_bytes(v) for v in node["enum"]}))
            return Lit(options[0]) if len(options) == 1 else LitSet(options)

        typ = node.get("type")
        if isinstance(typ, list):
            raise UnsupportedSchema(f"{hint}: type lists; Pydantic emits anyOf instead")
        match typ:
            case "string":
                return Str(node.get("maxLength"))
            case "integer":
                return Int()
            case "number":
                return Num()
            case "boolean":
                return LitSet((b"false", b"true"))
            case "null":
                return Lit(b"null")
            case "array":
                return self.array(node, hint)
            case "object":
                return self.object(node, hint)
        raise UnsupportedSchema(f"{hint}: no type, enum, const, anyOf or $ref")

    def array(self, node: dict, hint: str) -> Ref:
        if "items" not in node or not isinstance(node["items"], dict):
            raise UnsupportedSchema(f"{hint}: arrays need a single `items` schema")
        item = self.symbol(node["items"], f"{hint}[]")
        rest, more = Ref(f"{hint}/rest"), Ref(f"{hint}/more")
        self.add_rule(rest.name, ((Lit(b"]"),), (item, more)))
        self.add_rule(more.name, ((Lit(b"]"),), (Lit(b","), item, more)))
        return self.add_rule(hint, ((Lit(b"["), rest),))

    def object(self, node: dict, hint: str) -> Ref:
        props = node.get("properties", {})
        extra = node.get("additionalProperties", False)
        if extra not in (False, None) and not props:
            raise UnsupportedSchema(f"{hint}: free-form objects (additionalProperties without properties)")
        seq: list[Symbol] = [Lit(b"{")]
        for i, (key, sub) in enumerate(props.items()):
            seq.append(Lit((b"," if i else b"") + _json_bytes(key) + b":"))
            seq.append(self.symbol(sub, f"{hint}.{key}"))
        seq.append(Lit(b"}"))
        ref = self.add_rule(hint, (tuple(seq),))
        self.objects.add(ref.name)
        return ref


def _merge_lits(seq: Seq) -> Seq:
    out: list[Symbol] = []
    for sym in seq:
        if isinstance(sym, Lit) and out and isinstance(out[-1], Lit):
            out[-1] = Lit(out[-1].data + sym.data)
        else:
            out.append(sym)
    return tuple(out)


def compile_schema(schema: dict) -> Grammar:
    """Compile a JSON Schema (Pydantic `model_json_schema()` output) into an LL(1) byte grammar."""
    c = _Compiler(schema)
    top = {k: v for k, v in schema.items() if k != "$defs"}
    sym = c.symbol(top, schema.get("title", "root") if "$ref" not in top else "root")
    start = sym.name if isinstance(sym, Ref) else c.add_rule("root", ((sym,),)).name
    return Grammar.build(c.rules, start, frozenset(c.objects))

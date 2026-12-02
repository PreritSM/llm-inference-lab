import pytest
from gcd.grammar import (
    Grammar,
    GrammarError,
    Int,
    Lit,
    LitSet,
    Num,
    Ref,
    Str,
    UnsupportedSchema,
    compile_schema,
)
from gcd.models import MODELS
from gcd.models import unbounded_schema as schema_for  # frozen compiler predates DECISIONS 47


@pytest.mark.parametrize("name", list(MODELS))
def test_every_test_model_compiles_ll1(name):
    g = compile_schema(schema_for(name))
    assert g.start in g.rules
    assert g.start in g.objects  # every test model is an object at the top


def test_person_grammar_golden():
    assert str(compile_schema(schema_for("person"))) == (
        "Person       → '{\"name\":' STR(40) ',\"age\":' INT ',\"email\":' Person.email "
        "',\"is_member\":' ('false' | 'true') '}'\n"
        "Person.email → STR(60) | 'null'"
    )


def test_adjacent_literals_are_merged():
    (seq,) = compile_schema(schema_for("person")).rules["Person"]
    assert seq[0] == Lit(b'{"name":')
    assert seq[-1] == Lit(b"}")
    assert not any(isinstance(a, Lit) and isinstance(b, Lit) for a, b in zip(seq, seq[1:], strict=False))


def test_dispatch_picks_alternative_by_first_byte():
    g = compile_schema(schema_for("person"))
    assert g.dispatch["Person.email"] == {ord('"'): 0, ord("n"): 1}
    assert g.dispatch["Person"] == {ord("{"): 0}


def test_list_rules():
    g = compile_schema(schema_for("product"))
    assert g.rules["Product.tags"] == ((Lit(b"["), Ref("Product.tags/rest")),)
    assert g.rules["Product.tags/rest"] == ((Lit(b"]"),), (Str(20), Ref("Product.tags/more")))
    assert g.rules["Product.tags/more"] == ((Lit(b"]"),), (Lit(b","), Str(20), Ref("Product.tags/more")))


def test_enum_def_and_literal_become_litsets():
    order = compile_schema(schema_for("order"))
    assert order.rules["OrderStatus"] == (
        (LitSet((b'"cancelled"', b'"delivered"', b'"pending"', b'"shipped"')),),
    )
    product = compile_schema(schema_for("product"))
    assert LitSet((b'"EUR"', b'"GBP"', b'"USD"')) in product.rules["Product"][0]


def test_optional_ref_is_ref_or_null():
    g = compile_schema(schema_for("customer"))
    assert g.rules["Customer.billing"] == ((Ref("Address"),), (Lit(b"null"),))
    assert g.objects == {"Customer", "Address"}


@pytest.mark.parametrize(("name", "rule", "child"), [
    ("org_chart", "OrgNode.reports/more",
     ((Lit(b"]"),), (Lit(b","), Ref("OrgNode"), Ref("OrgNode.reports/more")))),
    ("comment_thread", "Comment.reply", ((Ref("Comment"),), (Lit(b"null"),))),
])
def test_recursive_models(name, rule, child):
    g = compile_schema(schema_for(name))
    assert g.rules[rule] == child
    assert g.objects == {g.start}


def test_non_ascii_keys_and_enum_values_are_raw_utf8():
    g = compile_schema({
        "type": "object", "title": "T",
        "properties": {"café": {"enum": ["ñ", "ü"]}},
    })
    assert g.rules["T"] == ((Lit('{"café":'.encode()), LitSet(('"ñ"'.encode(), '"ü"'.encode())), Lit(b"}")),)


def test_scalar_root_gets_a_root_rule():
    g = compile_schema({"type": "string"})
    assert g.start == "root" and g.rules["root"] == ((Str(None),),)
    assert g.objects == frozenset()


def test_single_value_enum_and_const_are_literals():
    g = compile_schema({"type": "object", "title": "T", "properties": {
        "a": {"enum": ["x"]}, "b": {"const": 3}}})
    assert g.rules["T"] == ((Lit(b'{"a":"x","b":3}'),),)


# --- LL(1) violations ---------------------------------------------------------------------------------


@pytest.mark.parametrize("branches", [
    [{"type": "string"}, {"type": "string", "maxLength": 3}],  # both start with '"'
    [{"type": "integer"}, {"type": "number"}],  # both start with '-' or a digit
    [{"enum": ["a", "b"]}, {"type": "string"}],
])
def test_first_first_conflict_raises(branches):
    with pytest.raises(GrammarError, match="FIRST/FIRST"):
        compile_schema({"anyOf": branches})


def test_first_follow_conflict_raises():
    # INT followed by a digit: after "1" the parser can't tell "12" (one INT) from "1" "2".
    with pytest.raises(GrammarError, match="FIRST/FOLLOW"):
        Grammar.build({"S": ((Int(), Lit(b"7")),)}, "S")
    with pytest.raises(GrammarError, match="FIRST/FOLLOW"):
        Grammar.build({"S": ((Num(), Ref("T")),), "T": ((Lit(b"e"),),)}, "S")
    # A LitSet where one option extends another, followed by that extension byte.
    with pytest.raises(GrammarError, match="FIRST/FOLLOW"):
        Grammar.build({"S": ((LitSet((b"1", b"12")), Lit(b"2")),)}, "S")


def test_follow_reaches_through_tail_refs():
    # S → INT T, T → '5' | ';' : INT's follow is FIRST(T), which contains a digit.
    with pytest.raises(GrammarError, match="FIRST/FOLLOW"):
        Grammar.build({"S": ((Int(), Ref("T")),), "T": ((Lit(b"5"),), (Lit(b";"),))}, "S")
    Grammar.build({"S": ((Int(), Ref("T")),), "T": ((Lit(b","),), (Lit(b";"),))}, "S")  # fine


def test_undefined_ref_raises():
    with pytest.raises(GrammarError, match="undefined"):
        Grammar.build({"S": ((Ref("X"),),)}, "S")


# --- out-of-scope schemas -----------------------------------------------------------------------------


@pytest.mark.parametrize("schema", [
    {"type": "string", "pattern": "^a+$"},
    {"type": "integer", "minimum": 0},
    {"type": "string", "format": "date"},
    {"type": ["string", "null"]},
    {"type": "array", "prefixItems": [{"type": "string"}]},
    {"type": "array"},
    {"type": "object", "additionalProperties": True},
    {"$ref": "https://example.com/schema"},
    {},
])
def test_unsupported_schemas_raise(schema):
    with pytest.raises(UnsupportedSchema):
        compile_schema(schema)

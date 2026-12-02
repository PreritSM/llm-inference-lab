"""XGrammar adapter on a tiny raw vocab (CPU, no model download). Skipped where xgrammar isn't installed.

The end-to-end test is also the DECISIONS 42 first-minute check: if XGrammar ignored a keyword the test
models rely on (maxLength, $ref/$defs, recursion, enums, anyOf-with-null), some output that ended with EOS
would fail the validator here.
"""

from importlib.metadata import version
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
xgr = pytest.importorskip("xgrammar")

from gcd.decode import NoValidToken, greedy_decode  # noqa: E402
from gcd.models import MODELS, schema_for  # noqa: E402
from gcd.validate import Outcome, validate_output  # noqa: E402
from gcd.xgr_mask import (  # noqa: E402
    GRAMMAR_SETTINGS,
    RejectedToken,
    XGrammarMasker,
    compile_schemas,
    grammar_config,
)
from test_validate import VALID, compact  # noqa: E402

# Printable ASCII, a few multi-character tokens that span grammar boundaries, then EOS.
MULTI = ['{"', '":', '","', '"}', "},", "null", "true", "false", "]}", '[{"']
VOCAB = [chr(c) for c in range(32, 127)] + MULTI + ["</s>"]
EOS = len(VOCAB) - 1
TOK = {s: i for i, s in enumerate(VOCAB)}
V = len(VOCAB)


@pytest.fixture(scope="module")
def compiled():
    info = xgr.TokenizerInfo(VOCAB, xgr.VocabType.RAW, vocab_size=V, stop_token_ids=[EOS])
    return compile_schemas(info, {name: schema_for(name) for name in MODELS})


def masker(compiled, name):
    return XGrammarMasker(compiled[name].grammar, vocab_size=V, device="cpu")


def allowed(logits) -> set[str]:
    return {VOCAB[i] for i in torch.isfinite(logits[0]).nonzero().flatten().tolist()}


def tokenize(text: str) -> list[int]:
    """Greedy longest match over VOCAB."""
    ids, i = [], 0
    while i < len(text):
        tok = max((t for t in VOCAB[:-1] if text.startswith(t, i)), key=len)
        ids.append(TOK[tok])
        i += len(tok)
    return ids


def test_every_schema_compiles(compiled):
    assert set(compiled) == set(MODELS)
    assert all(c.compile_ms > 0 for c in compiled.values())


def test_first_step_allows_only_an_object_start(compiled):
    logits = torch.zeros(1, V)
    masker(compiled, "person")(logits, [])
    assert allowed(logits) == {"{", '{"'}  # compact: no leading whitespace, and EOS is masked


@pytest.mark.parametrize("name", list(MODELS))
def test_a_valid_document_stays_allowed_and_eos_only_at_the_end(compiled, name):
    ids = tokenize(compact(VALID[name]))
    m = masker(compiled, name)
    for step, tok in enumerate(ids):
        logits = torch.zeros(1, V)
        m(logits, ids[:step])
        assert torch.isfinite(logits[0, tok]), f"step {step}: {VOCAB[tok]!r} masked"
        assert not torch.isfinite(logits[0, EOS]), f"step {step}: EOS allowed before the end"
    logits = torch.zeros(1, V)
    m(logits, ids)
    assert torch.isfinite(logits[0, EOS])


def test_max_length_is_enforced(compiled):
    # Person.name has max_length=40: after 40 characters the string must close.
    m = masker(compiled, "person")
    ids = tokenize('{"name":"' + "a" * 39)
    for step in range(len(ids) + 1):
        logits = torch.zeros(1, V)
        m(logits, ids[:step])
    assert "a" in allowed(logits)  # 39 → the 40th is still fine
    ids.append(TOK["a"])
    logits = torch.zeros(1, V)
    m(logits, ids)
    assert "a" not in allowed(logits)
    assert allowed(logits) and all(t.startswith('"') for t in allowed(logits))


def allowed_after(compiled, name: str, prefix: str) -> set[str]:
    """Feed `prefix` through a fresh masker (each token must be allowed) and return what may follow."""
    ids = tokenize(prefix)
    m = masker(compiled, name)
    for step in range(len(ids) + 1):
        logits = torch.zeros(1, V)
        m(logits, ids[:step])
        if step < len(ids):
            assert torch.isfinite(logits[0, ids[step]]), f"{prefix[:40]}…: {VOCAB[ids[step]]!r} masked"
    return allowed(logits)


def test_max_items_is_enforced(compiled):
    # DECISIONS 47: Product.tags has maxItems 8. After 7 tags "," may follow; after 8 only the list closes.
    head = '{"sku":"a","title":"b","price":1,"currency":"USD","in_stock":true,"tags":['
    assert "," in allowed_after(compiled, "product", head + ",".join(['"t"'] * 7))
    assert allowed_after(compiled, "product", head + ",".join(['"t"'] * 8)) <= {"]", "]}"}


def test_optional_child_depth_cap(compiled):
    # Comment has MAX_DEPTH 3: at level 2 a reply may open; at level 3 it can only be null.
    node = '{"author":"a","text":"b","upvotes":1,"edited":false,"reply":'
    assert "{" in allowed_after(compiled, "comment_thread", node * 2)
    assert allowed_after(compiled, "comment_thread", node * 3) <= {"n", "null"}


def test_list_child_depth_cap(compiled):
    # OrgNode has MAX_DEPTH 3: level-3 nodes can only have "reports":[].
    node = '{"name":"a","role":"b","headcount":1,"reports":['
    assert "{" in allowed_after(compiled, "org_chart", node * 2)
    assert allowed_after(compiled, "org_chart", node * 3) <= {"]", "]}"}


class RandomLM(torch.nn.Module):
    """Random logits, biased toward closing tokens so most walks end before max_new_tokens."""

    def __init__(self, seed):
        super().__init__()
        self.gen = torch.Generator().manual_seed(seed)
        self.bias = torch.zeros(V)
        for s in ['"', "}", "]", ",", '"}', "]}", "},", "</s>"]:
            self.bias[TOK[s]] = 3.0

    def forward(self, input_ids, cache=None, use_cache=True, logits_to_keep=0):
        logits = torch.randn(1, 1, V, generator=self.gen) + self.bias
        return SimpleNamespace(logits=logits, cache=None)


@pytest.mark.parametrize("name", list(MODELS))
def test_random_walks_that_end_are_schema_valid(compiled, name):
    ended = 0
    for seed in range(8):
        r = greedy_decode(RandomLM(seed), torch.tensor([[0]]), max_new_tokens=400, eos_token_ids=[EOS],
                          logits_fn=masker(compiled, name))
        assert r.finish_reason in ("eos", "length"), r.finish_reason
        if r.finish_reason == "eos":
            ended += 1
            text = "".join(VOCAB[t] for t in r.token_ids[:-1])
            v = validate_output(text, name, truncated=False)
            assert v.outcome is Outcome.VALID, (seed, text, v.error)
    assert ended > 0


def test_rejected_token_is_a_bug_not_an_invalid_output(compiled):
    m = masker(compiled, "person")
    m(torch.zeros(1, V), [])
    with pytest.raises(RejectedToken):
        m(torch.zeros(1, V), [TOK["x"]])  # 'x' was masked at step 0


def test_dead_end_raises_no_valid_token(compiled):
    m = masker(compiled, "person")

    class DeadEnd:
        def accept_token(self, tok):
            return True

        def fill_next_token_bitmask(self, bitmask):
            bitmask.zero_()
            return True

    m.matcher = DeadEnd()
    with pytest.raises(NoValidToken):
        m(torch.zeros(1, V), [])


def test_all_true_bitmask_leaves_logits_untouched(compiled):
    m = masker(compiled, "person")

    class AllAllowed:
        def fill_next_token_bitmask(self, bitmask):
            return False

    m.matcher = AllAllowed()
    logits = torch.zeros(1, V)
    m(logits, [])
    assert torch.isfinite(logits).all()


def test_timing_records_every_call(compiled):
    ids = tokenize(compact(VALID["person"]))
    m = masker(compiled, "person")
    for step in range(len(ids) + 1):
        m(torch.zeros(1, V), ids[:step])
    t = m.timing()
    assert t["mask_steps"] == len(ids) + 1 == len(t["mask_cpu_ms"])
    assert len(t["mask_gpu_ms"]) == t["mask_steps"] - t["mask_steps_all_allowed"]
    assert all(x >= 0 for x in t["mask_cpu_ms"] + t["mask_gpu_ms"])
    assert t["mask_cpu_ms_total"] == pytest.approx(sum(t["mask_cpu_ms"]))
    assert t["mask_cpu_ms_median"] <= t["mask_cpu_ms_p90"]


def test_all_allowed_steps_are_counted_without_a_gpu_sample(compiled):
    m = masker(compiled, "person")

    class AllAllowed:
        def fill_next_token_bitmask(self, bitmask):
            return False

    m.matcher = AllAllowed()
    m(torch.zeros(1, V), [])
    t = m.timing()
    assert t["mask_steps"] == 1 and t["mask_steps_all_allowed"] == 1
    assert t["mask_gpu_ms"] == [] and t["mask_gpu_ms_median"] is None and t["mask_gpu_ms_total"] == 0


def test_timing_is_per_request(compiled):
    a = masker(compiled, "person")
    a(torch.zeros(1, V), [])
    b = masker(compiled, "person")
    assert b.timing()["mask_steps"] == 0 and a.timing()["mask_steps"] == 1


def test_dead_end_and_rejected_calls_are_still_timed(compiled):
    m = masker(compiled, "person")
    m(torch.zeros(1, V), [])
    with pytest.raises(RejectedToken):
        m(torch.zeros(1, V), [TOK["x"]])
    assert m.timing()["mask_steps"] == 2


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_cuda_events_give_gpu_time(compiled):
    ids = tokenize(compact(VALID["person"]))
    m = XGrammarMasker(compiled["person"].grammar, vocab_size=V, device="cuda")
    for step in range(len(ids) + 1):
        logits = torch.zeros(1, V, device="cuda")
        m(logits, ids[:step])
        assert torch.isfinite(logits[0, ids[step]] if step < len(ids) else logits[0, EOS])
    t = m.timing()
    assert len(t["mask_gpu_ms"]) == t["mask_steps"] - t["mask_steps_all_allowed"] > 0
    assert all(x >= 0 for x in t["mask_gpu_ms"]) and t["mask_gpu_ms_total"] > 0


@pytest.mark.parametrize("overlap", [False, True])
def test_grammar_config_records_settings(overlap):
    cfg = grammar_config(overlap=overlap)
    assert cfg["engine"] == "xgrammar" and cfg["xgrammar_version"] == version("xgrammar")
    assert cfg["any_whitespace"] is False and cfg["separators"] == [",", ":"]
    assert cfg["strict_mode"] is True and cfg["any_order"] is False and cfg["overlap"] is overlap
    assert cfg["mask_timing"] is True
    assert set(GRAMMAR_SETTINGS) <= set(cfg)

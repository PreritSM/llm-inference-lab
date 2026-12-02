"""Decode-loop logic on a scripted fake model (CPU). Skipped where torch isn't installed (the laptop)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from gcd.decode import NoValidToken, greedy_decode  # noqa: E402

VOCAB = 8
EOS = 7


class ScriptedLM(torch.nn.Module):
    """Emits `script[i]` as the argmax on call i (call 0 = prefill) and records what it was fed."""

    def __init__(self, script):
        super().__init__()
        self.script = script
        self.calls = []

    def forward(self, input_ids, cache=None, use_cache=True, logits_to_keep=0):
        self.calls.append((input_ids.tolist(), cache))
        logits = torch.zeros(1, input_ids.shape[1], VOCAB)
        logits[0, -1, self.script[len(self.calls) - 1]] = 1.0
        logits[0, -1, 0] = 0.5  # runner-up, so masking the argmax picks token 0
        return SimpleNamespace(logits=logits, cache=f"kv{len(self.calls)}")


def prompt():
    return torch.tensor([[1, 2, 3]])


def test_stops_at_eos_and_feeds_back_tokens_with_the_cache():
    lm = ScriptedLM([4, 5, EOS])
    r = greedy_decode(lm, prompt(), max_new_tokens=10, eos_token_ids=[EOS])
    assert r.token_ids == [4, 5, EOS] and r.finish_reason == "eos"
    assert lm.calls == [([[1, 2, 3]], None), ([[4]], "kv1"), ([[5]], "kv2")]
    assert r.prompt_tokens == 3 and r.new_tokens == 3
    assert r.total_ms >= r.prefill_ms >= 0
    assert r.decode_ms > 0 and r.decode_tokens_per_s == pytest.approx(3 / (r.decode_ms / 1e3))


def test_length_stop_skips_the_wasted_forward():
    lm = ScriptedLM([4, 4, 4, 4])
    r = greedy_decode(lm, prompt(), max_new_tokens=3, eos_token_ids=[EOS])
    assert r.token_ids == [4, 4, 4] and r.finish_reason == "length"
    assert len(lm.calls) == 3  # prefill + 2 decode steps, not 4


@pytest.mark.parametrize("overlap", [False, True])  # on CPU there is no barrier either way
def test_logits_fn_sees_the_prefix_and_masks_in_place(overlap):
    seen = []

    def logits_fn(logits, generated):
        seen.append(list(generated))
        if len(generated) == 1:
            logits[0, 5] = float("-inf")  # forbid the model's argmax at step 2

    r = greedy_decode(ScriptedLM([4, 5, EOS]), prompt(), max_new_tokens=10, eos_token_ids=[EOS],
                      logits_fn=logits_fn, overlap=overlap)
    assert r.token_ids[:2] == [4, 0]
    assert seen[:2] == [[], [4]]


def test_no_valid_token_stops_decoding():
    def logits_fn(logits, generated):
        if generated:
            raise NoValidToken

    r = greedy_decode(ScriptedLM([4, 5]), prompt(), max_new_tokens=10, eos_token_ids=[EOS],
                      logits_fn=logits_fn)
    assert r.token_ids == [4] and r.finish_reason == "no_valid_token"


def test_rejects_batches():
    with pytest.raises(ValueError):
        batch = torch.ones(2, 3, dtype=torch.long)
        greedy_decode(ScriptedLM([4]), batch, max_new_tokens=1, eos_token_ids=[EOS])

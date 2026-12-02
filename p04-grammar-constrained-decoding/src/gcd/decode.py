"""Hand-written greedy decode loop with a KV cache, batch 1, and a logit-mask hook.

Both arms run this exact loop. With `logits_fn=None` it is the "unconstrained greedy" baseline; the
constrained arm passes a `logits_fn` that masks disallowed tokens to -inf *in place* (for XGrammar: one
bitmask kernel, see `gcd.xgr_mask`), so the loop adds no conversion work of its own. Per step the hot
path is: [logits_fn] → argmax → one `.item()` (needed anyway for the EOS check and the CPU-side
grammar) → one forward pass on the new token.

Overlap is a compared condition (DECISIONS 44). CUDA runs the forward pass asynchronously, so the
CPU grammar work can run while the GPU is still busy with it:
- `overlap=False` (default): synchronize before `logits_fn`, so each step is strictly
  forward → grammar (CPU) → mask (GPU) → argmax. Its overhead is the upper bound. The baseline waits for
  the same forward at its `.item()` anyway, so the barrier itself costs ~nothing.
- `overlap=True`: no barrier. The grammar work runs while the forward executes, and the mask kernel is
  queued behind the forward on the same stream, so results are identical. This is what production
  engines do.

transformers 5.x renamed `past_key_values` to `cache` (in the forward kwarg and the output field), so
this file uses `cache`; it is the same per-layer KV cache.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from common.bench import now_ms

FinishReason = Literal["eos", "length", "no_valid_token"]

# logits_fn(logits [1, vocab], generated_ids_so_far) -> None. Sets disallowed logits to -inf in place.
LogitsFn = Callable[[torch.Tensor, Sequence[int]], None]


class NoValidToken(Exception):  # noqa: N818  (it is a stop signal, not an error)
    """Raised by a logits_fn when the grammar allows no token; decoding stops and the output is invalid."""


@dataclass(frozen=True)
class DecodeResult:
    token_ids: list[int]  # generated tokens, including the final EOS if one was produced
    finish_reason: FinishReason
    prompt_tokens: int
    prefill_ms: float  # prompt forward pass + first-token logits
    decode_ms: float  # everything after prefill, mask time included
    total_ms: float

    @property
    def new_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def tokens_per_s(self) -> float:
        """Generated tokens / end-to-end wall time, prefill included (secondary metric)."""
        return self.new_tokens / (self.total_ms / 1e3) if self.total_ms > 0 else 0.0

    @property
    def decode_tokens_per_s(self) -> float:
        """Generated tokens / decode-phase wall time, prefill excluded (headline metric, DECISIONS 45).

        Prefill is the same prompt in both arms and the mask acts only while decoding, so this compares
        per-token cost without the arms' different output lengths changing how much prefill is diluted.
        """
        return self.new_tokens / (self.decode_ms / 1e3) if self.decode_ms > 0 else 0.0


@torch.inference_mode()
def greedy_decode(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_ids: Iterable[int],
    logits_fn: LogitsFn | None = None,
    overlap: bool = False,
) -> DecodeResult:
    """Greedy-decode one request. `input_ids` is [1, prompt_len] on the model's device."""
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"batch 1 only; got input_ids of shape {tuple(input_ids.shape)}")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    eos = frozenset(eos_token_ids)
    generated: list[int] = []
    finish: FinishReason = "length"

    t0 = now_ms()
    out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    cache, logits = out.cache, out.logits[:, -1, :]
    t_prefill = now_ms()

    while True:
        if logits_fn is not None:
            if not overlap and logits.is_cuda:
                torch.cuda.synchronize(logits.device)  # no overlap: grammar work starts after the forward
            try:
                logits_fn(logits, generated)  # in place; `logits` is a view nothing else reads
            except NoValidToken:
                finish = "no_valid_token"
                break
        next_id = logits.argmax(dim=-1, keepdim=True)  # [1, 1]
        tok = next_id.item()
        generated.append(tok)
        if tok in eos:
            finish = "eos"
            break
        if len(generated) >= max_new_tokens:
            break  # finish = "length"; skip the forward whose logits would be thrown away
        out = model(input_ids=next_id, cache=cache, use_cache=True)
        cache, logits = out.cache, out.logits[:, -1, :]

    t_end = now_ms()
    return DecodeResult(
        token_ids=generated,
        finish_reason=finish,
        prompt_tokens=input_ids.shape[1],
        prefill_ms=t_prefill - t0,
        decode_ms=t_end - t_prefill,
        total_ms=t_end - t0,
    )


def eos_ids(model: torch.nn.Module, tokenizer) -> list[int]:
    """EOS ids from the generation config (Llama 3.x Instruct: <|end_of_text|>, <|eom_id|>, <|eot_id|>)."""
    ids = model.generation_config.eos_token_id
    if ids is None:
        ids = tokenizer.eos_token_id
    return sorted({ids} if isinstance(ids, int) else set(ids))

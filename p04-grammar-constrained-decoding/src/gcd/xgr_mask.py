"""XGrammar backend for the constrained arm ("XGrammar-masked greedy", DECISIONS 42 and 43).

XGrammar compiles each JSON Schema against the tokenizer and, per step, fills a packed token bitmask
(int32 [1, ceil(vocab/32)], one bit per token, on the CPU). `XGrammarMasker` is the `logits_fn` our
decode loop calls. Per step, its whole cost is:

    1. grammar work (CPU): accept the previous token, fill the bitmask
    2. copy the 16 KB bitmask into a preallocated tensor on the logits' device
    3. one kernel, `apply_token_bitmask_inplace`, which sets disallowed logits to -inf

There is no bool-mask conversion and no new logits tensor. If XGrammar reports that every token is allowed,
steps 2 and 3 are skipped, as XGrammar intends. Stop tokens (all Llama 3 EOS ids) are allowed only when
the JSON can end. Whether this runs after the forward pass finishes or while it runs is the loop's
`overlap` setting (DECISIONS 44); the work done here is the same either way.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version

import torch
import xgrammar as xgr

from gcd.decode import NoValidToken

# Compact JSON (DECISIONS 40): no free whitespace, and explicit separators, because XGrammar's default
# separators contain spaces. strict_mode forbids properties the schema doesn't list; any_order=False keeps
# the schema's property order (XGrammar's default, set explicitly so it is recorded).
GRAMMAR_SETTINGS: dict = {
    "any_whitespace": False, "separators": (",", ":"), "strict_mode": True, "any_order": False,
}


def grammar_config(*, overlap: bool) -> dict:
    """What goes into every result record's config for a constrained arm."""
    return {
        "engine": "xgrammar",
        "xgrammar_version": version("xgrammar"),  # the package has no top-level __version__
        **{k: list(v) if isinstance(v, tuple) else v for k, v in GRAMMAR_SETTINGS.items()},
        "overlap": overlap,  # DECISIONS 44: grammar work overlapping the forward pass, or not
    }


def tokenizer_info(tokenizer, *, vocab_size: int, stop_token_ids: Iterable[int]) -> xgr.TokenizerInfo:
    """`vocab_size` must be the logits width (`model.config.vocab_size`), not `len(tokenizer)`."""
    return xgr.TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=vocab_size, stop_token_ids=sorted(set(stop_token_ids))
    )


@dataclass(frozen=True)
class CompiledSchema:
    grammar: xgr.CompiledGrammar
    compile_ms: float  # one-off cost per schema, reported separately from per-token mask time


def compile_schemas(info: xgr.TokenizerInfo, schemas: Mapping[str, dict]) -> dict[str, CompiledSchema]:
    """Compile each schema once and time it. The compiler cache is off, so every compile is cold."""
    compiler = xgr.GrammarCompiler(info, cache_enabled=False)
    out = {}
    for name, schema in schemas.items():
        t0 = time.perf_counter_ns()
        grammar = compiler.compile_json_schema(json.dumps(schema), **GRAMMAR_SETTINGS)
        out[name] = CompiledSchema(grammar, (time.perf_counter_ns() - t0) / 1e6)
    return out


class RejectedToken(RuntimeError):
    """The matcher rejected the token the masked argmax picked. That is a bug, not an invalid output."""


class XGrammarMasker:
    """`logits_fn` for one request: create a new one per request (it owns the matcher's state)."""

    def __init__(self, compiled: xgr.CompiledGrammar, *, vocab_size: int, device: torch.device | str):
        self.matcher = xgr.GrammarMatcher(compiled)
        self.bitmask = xgr.allocate_token_bitmask(1, vocab_size)  # CPU int32 [1, ceil(V/32)]
        if torch.device(device).type == "cuda":
            # Pinned, so the copy is a true async DMA queued behind the forward (needed for overlap=True).
            # Safe to refill next step: the loop's `.item()` waits for the copy before the next fill.
            self.bitmask = self.bitmask.pin_memory()
        self.device_bitmask = self.bitmask.to(device)  # allocated once, refilled with copy_

    def __call__(self, logits: torch.Tensor, generated: Sequence[int]) -> None:
        # 1. grammar work (CPU)
        if generated and not self.matcher.accept_token(generated[-1]):
            raise RejectedToken(f"matcher rejected token {generated[-1]} at step {len(generated)}")
        if not self.matcher.fill_next_token_bitmask(self.bitmask):
            return  # every token allowed: nothing to apply
        if not self.bitmask.any():
            raise NoValidToken  # dead end: no token keeps the output valid
        # 2. copy 16 KB to the logits' device
        self.device_bitmask.copy_(self.bitmask, non_blocking=True)
        # 3. one masking kernel
        xgr.apply_token_bitmask_inplace(logits, self.device_bitmask)

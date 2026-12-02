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

Mask timing is always on (M3) and recorded as `mask_timing: true`, so the measured tokens/s includes its
small cost. Per step:
- CPU time of step 1 (`perf_counter_ns`, the dead-end check included);
- GPU time of steps 2 and 3, bracketed by CUDA events: no extra sync, so both overlap modes stay honest.
  On a CPU device (tests) steps 2 and 3 are synchronous and timed with `perf_counter_ns`.
Steps where every token is allowed have no GPU part; they are counted, not logged as 0 ms.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version

import torch
import xgrammar as xgr

from common.bench import summarize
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
        "mask_timing": True,  # per-step CPU timer + CUDA events, always on (M3); included in tokens/s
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
        self.is_cuda = torch.device(device).type == "cuda"
        if self.is_cuda:
            # Pinned, so the copy is a true async DMA queued behind the forward (needed for overlap=True).
            # Safe to refill next step: the loop's `.item()` waits for the copy before the next fill.
            self.bitmask = self.bitmask.pin_memory()
        self.device_bitmask = self.bitmask.to(device)  # allocated once, refilled with copy_
        self.cpu_ms: list[float] = []  # step 1, every call
        self.steps_all_allowed = 0  # calls that skipped steps 2-3
        self._gpu_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []  # steps 2-3 on CUDA
        self._gpu_ms: list[float] = []  # steps 2-3, resolved (or timed directly on a CPU device)

    def __call__(self, logits: torch.Tensor, generated: Sequence[int]) -> None:
        # 1. grammar work (CPU)
        t0 = time.perf_counter_ns()
        try:
            if generated and not self.matcher.accept_token(generated[-1]):
                raise RejectedToken(f"matcher rejected token {generated[-1]} at step {len(generated)}")
            needs_mask = self.matcher.fill_next_token_bitmask(self.bitmask)
            if needs_mask and not self.bitmask.any():
                raise NoValidToken  # dead end: no token keeps the output valid
        finally:
            self.cpu_ms.append((time.perf_counter_ns() - t0) / 1e6)
        if not needs_mask:
            self.steps_all_allowed += 1
            return  # every token allowed: nothing to apply
        if self.is_cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            self._apply(logits)
            end.record()
            self._gpu_events.append((start, end))
        else:
            t1 = time.perf_counter_ns()
            self._apply(logits)
            self._gpu_ms.append((time.perf_counter_ns() - t1) / 1e6)

    def _apply(self, logits: torch.Tensor) -> None:
        # 2. copy 16 KB to the logits' device
        self.device_bitmask.copy_(self.bitmask, non_blocking=True)
        # 3. one masking kernel
        xgr.apply_token_bitmask_inplace(logits, self.device_bitmask)

    def gpu_ms(self) -> list[float]:
        """Per-call time of steps 2-3. Call after the decode: it waits for the last CUDA event."""
        if self._gpu_events:
            self._gpu_events[-1][1].synchronize()
            self._gpu_ms.extend(start.elapsed_time(end) for start, end in self._gpu_events)
            self._gpu_events.clear()
        return self._gpu_ms

    def timing(self) -> dict:
        """This request's mask timing: median/p90/total per part, plus the raw per-call samples."""
        out: dict = {"mask_steps": len(self.cpu_ms), "mask_steps_all_allowed": self.steps_all_allowed}
        for part, xs in (("cpu", self.cpu_ms), ("gpu", self.gpu_ms())):
            stats = summarize(xs) if xs else None
            out[f"mask_{part}_ms_median"] = stats.median_ms if stats else None
            out[f"mask_{part}_ms_p90"] = stats.p90_ms if stats else None
            out[f"mask_{part}_ms_total"] = sum(xs)
            out[f"mask_{part}_ms"] = list(xs)
        return out

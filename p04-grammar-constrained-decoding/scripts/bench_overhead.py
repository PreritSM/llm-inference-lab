"""Decode the test set with one arm and record validity + tokens/s per prompt.

    python scripts/bench_overhead.py --arm unconstrained             # baseline, all 200 prompts
    python scripts/bench_overhead.py --arm xgrammar                  # phase 1: XGrammar masks, no overlap
    python scripts/bench_overhead.py --arm xgrammar --overlap        # phase 2 only (DECISIONS 44)
    python scripts/bench_overhead.py --arm xgrammar --per-schema 1   # smoke test: 1 prompt per schema

Arms (DECISIONS 42–44), all on the same hand-written greedy loop:
    unconstrained                  "unconstrained greedy" (the baseline)
    xgrammar                       "XGrammar-masked greedy, no overlap" (headline; overhead upper bound)
    xgrammar --overlap             "XGrammar-masked greedy, overlap"

Writes one JSONL record per prompt to $RESULTS_DIR/decode_<arm>.jsonl (default: results/), fsynced as
soon as it is measured; prompts already in the file are skipped, so a dropped session resumes. The
xgrammar arm also writes one cold compile time per schema to compile_xgrammar.jsonl, and per-step mask
time (CPU accept + fill, GPU copy + kernel) into each record: median/p90/total in metrics, raw in extra.
Numbers from a T4 dev session are for debugging only; reported numbers come from the L4 launcher run.
"""

import argparse
import statistics
import sys
from collections import Counter
from pathlib import Path

import _paths  # noqa: F401
import torch
from gcd.decode import eos_ids, greedy_decode
from gcd.models import schema_for
from gcd.testset import DEFAULT_PATH, file_sha256, load_testset
from gcd.validate import validate_output
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.bench import set_seed
from common.env import require_gpu
from common.results import ResultsWriter, load_records, results_dir

PROJECT = "p04-grammar-constrained-decoding"
BASELINE_NAME = "unconstrained greedy"
# Llama 3.x chat templates stamp today's date into the system prompt; pin it so prompts are reproducible.
CHAT_DATE = "26 Jul 2024"


def pick_dtype(name: str) -> torch.dtype:
    if name != "auto":
        return getattr(torch, name)
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16  # T4 (sm_75) has no BF16


def summarize_file(path: Path, run_config: dict) -> None:
    recs = [
        r for r in load_records(path)
        if {k: r["config"].get(k) for k in run_config} == run_config
    ]
    if not recs:
        return
    n = len(recs)
    strict = Counter(r["metrics"]["outcome"] for r in recs)
    lenient = Counter(r["metrics"]["outcome_lenient"] for r in recs)

    def med_p90(xs):
        p90 = statistics.quantiles(xs, n=10, method="inclusive")[-1] if len(xs) > 1 else xs[0]
        return statistics.median(xs), p90

    # Decode tokens/s is recomputed from raw fields, so records written before it existed still count.
    metrics = [r["metrics"] for r in recs]
    dec = [m["new_tokens"] / (m["decode_ms"] / 1e3) for m in metrics if m["decode_ms"] > 0]
    e2e = [m["tokens_per_s"] for m in metrics]
    print(f"\n== {run_config['arm_name']} (baseline: {run_config['baseline_name']}) on {n} prompts ==")
    print(f"schema-valid (strict):  {strict['valid']}/{n} = {strict['valid'] / n:.1%}   {dict(strict)}")
    print(f"schema-valid (lenient): {lenient['valid']}/{n} = {lenient['valid'] / n:.1%}")
    print(f"truncated at max_new_tokens: {strict['truncated']}")
    finished = n - strict["truncated"]  # DECISIONS 46: headline validity is over outputs that ended
    if finished:
        print(f"schema-valid among finished (headline): {strict['valid']}/{finished} = "
              f"{strict['valid'] / finished:.1%}")
    truncated_ids = sorted(r["config"]["prompt_id"] for r in recs if r["metrics"]["outcome"] == "truncated")
    if truncated_ids:
        print(f"truncated prompts: {', '.join(truncated_ids)}")
    print("decode tokens/s (headline, prefill excluded): median {:.1f}, p90 {:.1f}".format(*med_p90(dec)))
    print("end-to-end tokens/s (prefill included):       median {:.1f}, p90 {:.1f}".format(*med_p90(e2e)))
    if run_config["arm"] != "xgrammar":
        return

    # DECISIONS 46: a constrained output that ended (not truncated) and is invalid is a real failure.
    failed = [r for r in recs if r["metrics"]["outcome"] not in ("valid", "truncated")]
    for r in failed:
        m = r["metrics"]
        print(f"FAILURE {r['config']['prompt_id']}: {m['outcome']} ({m['finish_reason']}) {m['error']}")
    print(f"finished but invalid (must be 0 for the 100% claim): {len(failed)}")

    # Per-token mask time, pooled over every step of every prompt (DECISIONS 45, M3).
    cpu = [x for r in recs for x in r["extra"]["mask_cpu_ms"]]
    gpu = [x for r in recs for x in r["extra"]["mask_gpu_ms"]]
    steps = sum(m["mask_steps"] for m in metrics)
    skipped = sum(m["mask_steps_all_allowed"] for m in metrics)
    mask_total = sum(m["mask_cpu_ms_total"] + m["mask_gpu_ms_total"] for m in metrics)
    print("mask CPU ms/step (accept + fill):        median {:.4f}, p90 {:.4f}".format(*med_p90(cpu)))
    if gpu:
        print("mask GPU ms/step (copy + apply kernel):  median {:.4f}, p90 {:.4f}".format(*med_p90(gpu)))
    print(f"mask steps: {steps} ({skipped} all-allowed, no GPU part)")
    print(f"mask CPU+GPU time / decode time: {mask_total / sum(m['decode_ms'] for m in metrics):.1%}"
          + ("  (CPU part partly hidden by overlap)" if run_config["overlap"] else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["unconstrained", "xgrammar"], required=True)
    ap.add_argument("--overlap", action="store_true",
                    help="xgrammar only: CPU grammar work overlaps the forward (phase 2, DECISIONS 44)")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--revision", default=None, help="model commit; default resolves main to its SHA")
    ap.add_argument("--dtype", choices=["auto", "float16", "bfloat16"], default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--testset", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (all from one schema)")
    ap.add_argument("--per-schema", type=int, default=None,
                    help="only the first N prompts of every schema (smoke tests that cover all schemas)")
    ap.add_argument("--warmup", type=int, default=3, help="untimed warmup requests")
    ap.add_argument("--expect-gpu", default=None, help="fail fast unless the GPU name contains this")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.overlap and args.arm != "xgrammar":
        ap.error("--overlap only applies to --arm xgrammar")

    if args.expect_gpu:
        require_gpu(args.expect_gpu)
    if not torch.cuda.is_available():
        raise RuntimeError("needs a CUDA GPU")
    set_seed(args.seed)

    rows = load_testset(args.testset)
    if args.per_schema is not None:
        taken = Counter()
        kept = []
        for row in rows:
            if taken[row["schema_name"]] < args.per_schema:
                taken[row["schema_name"]] += 1
                kept.append(row)
        rows = kept
    rows = rows[: args.limit]
    revision = args.revision or HfApi().model_info(args.model).sha
    dtype = pick_dtype(args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=revision, dtype=dtype, attn_implementation="sdpa"
    ).to("cuda").eval()
    eos = eos_ids(model, tok)
    vocab_size = model.config.vocab_size  # logits width; the bitmask must match it, not len(tok)
    if model.get_output_embeddings().weight.shape[0] != vocab_size:
        raise RuntimeError("config.vocab_size differs from the logits width")

    if args.arm == "unconstrained":
        arm_name, file_stem, arm_config = BASELINE_NAME, "decode_unconstrained", {}
    else:
        from gcd.xgr_mask import grammar_config

        mode = "overlap" if args.overlap else "no overlap"
        arm_name = f"XGrammar-masked greedy, {mode}"
        file_stem = f"decode_xgrammar_{mode.replace(' ', '')}"
        arm_config = grammar_config(overlap=args.overlap)

    run_config = {
        "arm": args.arm,
        "arm_name": arm_name,
        "baseline_name": BASELINE_NAME,
        **arm_config,
        "model_id": args.model,
        "model_revision": revision,
        "dtype": str(dtype).removeprefix("torch."),
        "attn_implementation": "sdpa",
        "decoding": "greedy",
        "batch_size": 1,
        "max_new_tokens": args.max_new_tokens,
        "vocab_size": vocab_size,
        "eos_token_ids": eos,
        "chat_date_string": CHAT_DATE,
        "testset_sha256": file_sha256(args.testset),
        "seed": args.seed,
    }

    def encode(row: dict) -> torch.Tensor:
        enc = tok.apply_chat_template(
            row["messages"], add_generation_prompt=True, return_tensors="pt", date_string=CHAT_DATE
        )
        return enc["input_ids"].to("cuda")

    logits_fn_for = None  # schema name -> a fresh per-request logits_fn
    if args.arm == "xgrammar":
        from gcd.xgr_mask import XGrammarMasker, compile_schemas, tokenizer_info

        names = sorted({row["schema_name"] for row in rows})
        info = tokenizer_info(tok, vocab_size=vocab_size, stop_token_ids=eos)
        compiled = compile_schemas(info, {n: schema_for(n) for n in names})
        compile_path = results_dir(PROJECT) / "compile_xgrammar.jsonl"
        with ResultsWriter(compile_path) as cw:
            for n in names:
                cconfig = {**{k: v for k, v in run_config.items() if k != "overlap"}, "schema_name": n}
                if not cw.exists(cconfig):
                    cw.write(cconfig, {"compile_ms": compiled[n].compile_ms})
                print(f"compiled {n:<16} {compiled[n].compile_ms:8.1f} ms (cold)")

        def logits_fn_for(name):
            return XGrammarMasker(compiled[name].grammar, vocab_size=vocab_size, device="cuda")

    def decode(row: dict, max_new_tokens: int):
        """Returns the decode result and this request's mask timing ({} for the unconstrained arm)."""
        logits_fn = logits_fn_for(row["schema_name"]) if logits_fn_for else None
        res = greedy_decode(model, encode(row), max_new_tokens=max_new_tokens, eos_token_ids=eos,
                            logits_fn=logits_fn, overlap=args.overlap)
        return res, (logits_fn.timing() if logits_fn else {})

    for row in rows[: args.warmup]:  # also JIT-compiles the bitmask kernel and warms the CUDA events
        decode(row, 32)

    out_path = results_dir(PROJECT) / f"{file_stem}.jsonl"
    print(f"writing {out_path}")
    with ResultsWriter(out_path) as w:
        for i, row in enumerate(rows):
            config = {**run_config, "prompt_id": row["id"], "schema_name": row["schema_name"]}
            if w.exists(config):
                continue
            res, timing = decode(row, args.max_new_tokens)
            # Per-request summary goes in metrics; the raw per-step samples go in extra.
            raw = {k: timing.pop(k) for k in ("mask_cpu_ms", "mask_gpu_ms") if k in timing}
            gen = [t for t in res.token_ids if t not in eos]
            text = tok.decode(gen, skip_special_tokens=False)
            truncated = res.finish_reason == "length"
            strict = validate_output(text, row["schema_name"], truncated=truncated)
            lenient = validate_output(text, row["schema_name"], truncated=truncated, lenient=True)
            w.write(
                config,
                {
                    "outcome": strict.outcome.value,
                    "outcome_lenient": lenient.outcome.value,
                    "error": strict.error,
                    "finish_reason": res.finish_reason,
                    "prompt_tokens": res.prompt_tokens,
                    "new_tokens": res.new_tokens,
                    "prefill_ms": res.prefill_ms,
                    "decode_ms": res.decode_ms,
                    "total_ms": res.total_ms,
                    "tokens_per_s": res.tokens_per_s,
                    "decode_tokens_per_s": res.decode_tokens_per_s,
                    **timing,
                },
                output_text=text,
                **raw,
            )
            mask = (f"  mask cpu {timing['mask_cpu_ms_median']:.3f} ms/step"
                    if timing.get("mask_cpu_ms_median") is not None else "")
            print(f"[{i + 1}/{len(rows)}] {row['id']:<18} {strict.outcome.value:<14} "
                  f"{res.new_tokens:>4} tok  {res.decode_tokens_per_s:6.1f} decode tok/s{mask}", flush=True)

    summarize_file(out_path, run_config)
    return 0


if __name__ == "__main__":
    sys.exit(main())

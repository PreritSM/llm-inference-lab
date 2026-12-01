"""Decode the test set with one arm and record validity + tokens/s per prompt.

    python scripts/bench_overhead.py --arm unconstrained            # all 200 prompts
    python scripts/bench_overhead.py --arm unconstrained --limit 5  # smoke test

Writes one JSONL record per prompt to $RESULTS_DIR/decode_<arm>.jsonl (default: results/), fsynced as
soon as it is measured; prompts already in the file are skipped, so a dropped session resumes.
Only the `unconstrained` arm (baseline "unconstrained greedy") exists until M4 adds `constrained`.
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
    tps = [r["metrics"]["tokens_per_s"] for r in recs]
    p90 = statistics.quantiles(tps, n=10, method="inclusive")[-1] if n > 1 else tps[0]
    print(f"\n== {run_config['arm']} ({run_config['baseline_name']}) on {n} prompts ==")
    print(f"schema-valid (strict):  {strict['valid']}/{n} = {strict['valid'] / n:.1%}   {dict(strict)}")
    print(f"schema-valid (lenient): {lenient['valid']}/{n} = {lenient['valid'] / n:.1%}")
    print(f"truncated at max_new_tokens: {strict['truncated']}")
    print(f"tokens/s: median {statistics.median(tps):.1f}, p90 {p90:.1f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["unconstrained"], required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--revision", default=None, help="model commit; default resolves main to its SHA")
    ap.add_argument("--dtype", choices=["auto", "float16", "bfloat16"], default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--testset", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts")
    ap.add_argument("--warmup", type=int, default=3, help="untimed warmup requests")
    ap.add_argument("--expect-gpu", default=None, help="fail fast unless the GPU name contains this")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.expect_gpu:
        require_gpu(args.expect_gpu)
    if not torch.cuda.is_available():
        raise RuntimeError("needs a CUDA GPU")
    set_seed(args.seed)

    rows = load_testset(args.testset)[: args.limit]
    revision = args.revision or HfApi().model_info(args.model).sha
    dtype = pick_dtype(args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=revision, dtype=dtype, attn_implementation="sdpa"
    ).to("cuda").eval()
    eos = eos_ids(model, tok)

    run_config = {
        "arm": args.arm,
        "baseline_name": BASELINE_NAME,
        "model_id": args.model,
        "model_revision": revision,
        "dtype": str(dtype).removeprefix("torch."),
        "attn_implementation": "sdpa",
        "decoding": "greedy",
        "batch_size": 1,
        "max_new_tokens": args.max_new_tokens,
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

    for row in rows[: args.warmup]:
        greedy_decode(model, encode(row), max_new_tokens=32, eos_token_ids=eos)

    out_path = results_dir(PROJECT) / f"decode_{args.arm}.jsonl"
    print(f"writing {out_path}")
    with ResultsWriter(out_path) as w:
        for i, row in enumerate(rows):
            config = {**run_config, "prompt_id": row["id"], "schema_name": row["schema_name"]}
            if w.exists(config):
                continue
            res = greedy_decode(model, encode(row), max_new_tokens=args.max_new_tokens, eos_token_ids=eos)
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
                },
                output_text=text,
            )
            print(f"[{i + 1}/{len(rows)}] {row['id']:<18} {strict.outcome.value:<14} "
                  f"{res.new_tokens:>4} tok  {res.tokens_per_s:6.1f} tok/s", flush=True)

    summarize_file(out_path, run_config)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Write the p04 test set: 10 schemas × 20 prompts = 200 chat requests as JSONL.

    python scripts/make_testset.py              # writes data/testset.jsonl
    python scripts/make_testset.py --check      # exit 1 if the committed file is stale

CPU only, no tokenizer. The committed file is what every run reads; its sha256 goes in each result.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import _paths  # noqa: F401
from gcd.testset import DEFAULT_PATH, DEFAULT_SEED, PROMPTS_PER_SCHEMA, build_testset, dumps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--per-schema", type=int, default=PROMPTS_PER_SCHEMA)
    ap.add_argument("--check", action="store_true", help="compare with --out instead of writing it")
    args = ap.parse_args()

    rows = build_testset(seed=args.seed, per_schema=args.per_schema)
    text = dumps(rows)
    if args.check:
        current = args.out.read_text(encoding="utf-8") if args.out.exists() else ""
        if current != text:
            print(f"{args.out} is stale: rerun scripts/make_testset.py", file=sys.stderr)
            return 1
        print(f"{args.out} is up to date ({len(rows)} rows)")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    counts = Counter(r["schema_name"] for r in rows)
    print(f"wrote {len(rows)} rows to {args.out}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

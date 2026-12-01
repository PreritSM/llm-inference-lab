# Grammar-constrained decoding engine (#4)

> Status: not started.

## Method

_TBD_

### Why the baseline is fair: one GPU→CPU sync per token in both arms

Both arms run the same hand-written greedy loop (`src/gcd/decode.py`). Each step calls
`next_id.item()`, which makes the CPU wait for the GPU and copy the chosen token id back. A natural
objection: *"Your baseline is slow because it syncs every token. A real engine wouldn't, so your
overhead number is too low."*

The unconstrained baseline needs the token id every step anyway, just to check for EOS, and Hugging
Face's own `model.generate()` also syncs every step for the same reason. So this loop is a realistic
baseline, not a deliberately slowed one, and both arms pay exactly the same sync cost. The only extra
cost in the constrained arm is the grammar and mask work, which is what the overhead number measures.

## Setup

Hardware, model IDs + revisions, library versions (from the results `env` field).

## Results

| Config | Metric | Baseline | Result | Record |
|---|---|---|---|---|
| | | | | |

## Limitations

_TBD_

## Reproduce

```bash
# exact commands, at tag p04-grammar-constrained-decoding-results-v<n>
```

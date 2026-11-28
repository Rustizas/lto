# Phase 2 — Training Qwen2.5-0.5B with the new tokens

**Question:** does the model learn Lithuanian better when its new tokens follow stem|ending (C)
than when they are picked by frequency alone (B)?

| Run | Tokenizer | Lithuanian characters per token |
|---|---|---|
| A | Qwen2.5 as it is | 2.35 |
| B | + 4,000 frequency merges (`B_frequency_4000`) | 3.68 |
| C | + 16,000 morphology-aware merges (`C_morphology_16000`) | 3.73 |

B and C cut Lithuanian into about the same number of tokens, so the comparison is about *where*
they cut. A shows how much the Lithuanian training helps on its own, without new tokens.

## The same in all three runs

- Start: Qwen2.5-0.5B as released.
- Text: the same ~1.2 GB of Lithuanian FineWeb-2 documents, read once, in blocks of 1,024 tokens in
  random order.
- Settings: 128 blocks per step, AdamW, learning rate 1e-4 (short warmup, then cosine down to 0), bf16.

B and C get new rows in the embedding table: each new token starts as the average of the Qwen
pieces it replaces (`valstyb` = average of `val`, `sty`, `b`).

## What we measure

Bits per character on three test texts the model never trains on:

- 4,000 lines of Lithuanian web text (FineWeb-2 test split, the same text as in Phase 1)
- FLORES Lithuanian (2,009 sentences)
- FLORES English (the same sentences): checks that the model does not forget English

Measured before training and after 1/16, 1/8, 1/4, 1/2 and all of the text. Per *character*, not
per token, so A, B and C are comparable. The training time is saved too: B and C have fewer
tokens for the same text, so they should train faster.

## Results

The three runs were done on one H100 NVL GPU on RunPod, one after another (B, C, A: 5 hours,
$18.30 for the whole pod). Bits per character after all of the text, lower is better:

| Run | FineWeb-2 LT | FLORES LT | FLORES EN | Tokens trained on | Training time |
|---|---|---|---|---|---|
| A | **1.102** | **1.231** | 1.504 | 482M | 117 min |
| B | 1.116 | 1.242 | **1.398** | 311M | 81 min |
| C | 1.113 | 1.238 | 1.399 | 306M | 80 min |

Before training: 2.63 (A), 3.05 (B) and 3.25 (C) on FineWeb-2 LT; English about 1.08 for all three.

- B and C turn the same text into 35–36% fewer tokens, so they need 31–32% less training time.
- A is still a little better on Lithuanian: B is 1.4% and C 1.0% worse on FineWeb-2
  (0.9% and 0.6% on FLORES).
- C is better than B on both Lithuanian tests: it closes 26–32% of B's gap to A. With one run
  each, this is promising, not proven.
- All three runs forget some English (1.08 → 1.40–1.50); A, which trains the longest, forgets
  the most.

All measurements are in `results/A.csv`, `B.csv` and `C.csv`, the plot is
`results/bits_per_char.png`, and the training logs are in `logs/`. The trained models
(about 1 GB each) are not in git.

## Run

On the GPU pod, from this folder:

```
pip install transformers==5.24.1 tokenizers==0.23.3 huggingface_hub pyarrow pandas
python -X utf8 1_data.py          # data/train.txt (1.2 GB) + the test texts
python -X utf8 2_train.py C 30    # quick test: 30 steps, shows speed and memory
python -X utf8 2_train.py A       # then the three runs
python -X utf8 2_train.py B
python -X utf8 2_train.py C
```

Needs from Phase 1: `scripts/4/data/test.txt`, `flores_lt.txt`, `flores_en.txt` and
`scripts/4/data/tokenizers/B_frequency_4000.json`, `C_morphology_16000.json`.

Then on the PC, with `results/` copied back: `python -X utf8 3_plot.py` makes
`results/bits_per_char.png` and prints a table.

Without a GPU, `2_train.py` uses tiny settings (blocks of 128 tokens, 4 test lines per text),
only to check that the code runs.

# Phase 1 — Extending Qwen2.5's tokenizer for Lithuanian

**Question:** is it better to add Lithuanian tokens by frequency alone, or by frequency while
respecting stem|ending boundaries?

| Variant | Tokenizer |
|---|---|
| A | Qwen2.5 tokenizer as it is (baseline) |
| B | + N frequency merges: continue BPE on Lithuanian text, always the most frequent pair |
| C | + N morphology-aware merges: the same, but pairs are only counted where the merged token would not cross a stem\|ending boundary |

N = 1k, 2k, 4k, 8k, 16k.

## Run

From this folder, with the repo's `.venv` (needs `spacy` + `python -m spacy download lt_core_news_sm`):

```
python -X utf8 1_data.py        # ~5 min  - downloads text, FLORES and the UD treebank into data/
python -X utf8 2_morphology.py  # ~1.5 min - stem|ending splits (spaCy) + reference (treebank)
python -X utf8 3_extend.py      # ~3.5 min - learns B and C, saves 10 tokenizers into data/tokenizers/
python -X utf8 4_evaluate.py    # ~1 min  - results/results.csv, 3 figures, results/examples.txt
```

## What each step does

1. **Data** — 300 MB of FineWeb-2 Lithuanian web text (random parquet row groups, because the
   files are ordered by crawl date), 20 MB of the FineWeb-2 test split, FLORES-200 Lithuanian and
   English (2,009 sentence pairs), and the UD treebank ALKSNIS.
2. **Morphology** — a word's stem is the common start of all forms of its base word (at least
   3 forms): namai, namų, namuose → `nam`. Base words come from spaCy for the training text
   (used to build C) and from human annotators in the treebank test part (used only to measure).
3. **Extend** — continue Qwen's BPE: count neighbouring token pairs in Lithuanian words, merge the
   most frequent one, repeat. In C a pair only counts where the new token stays inside the stem or
   inside the ending. A learned merge is applied everywhere (that's how BPE works), so C can still
   cross a boundary in some words — step 4 measures it.
4. **Evaluate** — for every tokenizer:
   - Lithuanian characters per token on the test text (higher = fewer tokens)
   - Lithuanian/English token ratio on FLORES (lower = closer to English)
   - English token count on FLORES (should not change)
   - % of treebank words whose stem|ending boundary is also a token boundary

## Results (first run, 2026-11-25)

| Variant | N | LT chars/token | LT/EN ratio (FLORES) | EN tokens | % words split at stem\|ending |
|---|---|---|---|---|---|
| A original | – | 2.35 | 2.06 | 53,875 | 57.7 |
| B frequency | 1k | 3.11 | 1.56 | 53,873 | 42.6 |
| B frequency | 4k | 3.68 | 1.33 | 53,871 | 31.9 |
| B frequency | 16k | 4.42 | 1.10 | 53,858 | 16.6 |
| C morphology | 1k | 2.97 | 1.63 | 53,873 | 54.6 |
| C morphology | 4k | 3.35 | 1.44 | 53,870 | 50.5 |
| C morphology | 16k | 3.73 | 1.29 | 53,860 | 46.1 |

(all N in `results/results.csv`)

- Both extensions cut Lithuanian tokens a lot: with 16k merges, 47% fewer tokens (B) and 37% fewer (C).
  B almost closes the gap to English on FLORES (ratio 2.06 → 1.10).
- English is untouched (token count changes by under 0.05%).
- B learns whole words (`gyventojų`), C learns stems and keeps the ending apart (`gyventoj|ų`).
  At the same compression C keeps far more words split at stem|ending: B 2k and C 4k both reach
  ~3.36 chars/token, with 37% vs 50% of words split correctly.
- The original scores 57.7% on alignment only because it cuts words into many small pieces —
  read alignment together with compression.
- Morphology quality: spaCy's stems agree with the human-annotated treebank on 91% of shared words.

Run times on a Ryzen 7 2700X: step 1 ~5 min, step 2 ~1.5 min, step 3 ~3.5 min, step 4 ~1 min.

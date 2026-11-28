# Phase 1, step 4: compare A (original Qwen2.5), B (frequency) and C (morphology) at every N.
#
#   results/results.csv           all numbers
#   results/chars_per_token.png   Lithuanian compression
#   results/aligned.png           morphological alignment
#   results/lt_en_ratio.png       LT/EN token ratio on FLORES
#   results/examples.txt          how A, B and C split a few words
#
# Run from scripts/4:  python -X utf8 4_evaluate.py

import os

import matplotlib.pyplot as plt
import pandas as pd
from tokenizers import Tokenizer

SIZES = [1000, 2000, 4000, 8000, 16000]
os.makedirs("results", exist_ok=True)

tokenizers = {("A_original", 0): Tokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")}
for name in ["B_frequency", "C_morphology"]:
    for n in SIZES:
        tokenizers[(name, n)] = Tokenizer.from_file(f"data/tokenizers/{name}_{n}.json")


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


test = read_lines("data/test.txt")
flores_lt = read_lines("data/flores_lt.txt")
flores_en = read_lines("data/flores_en.txt")
reference = [line.split("\t") for line in read_lines("data/reference.tsv")]  # [word, stem]


def count_tokens(tokenizer, lines):
    return sum(len(e.ids) for e in tokenizer.encode_batch(lines, add_special_tokens=False))


def is_aligned(tokenizer, word, stem):
    """Is the stem|ending boundary also a token boundary? The word is encoded as inside a
    sentence (' ' + word); offsets are character positions, so the boundary is at 1 + len(stem)."""
    b = 1 + len(stem)
    offsets = tokenizer.encode(" " + word, add_special_tokens=False).offsets
    return all(not (start < b < end) for start, end in offsets)


# %% 1. Sanity check: every tokenizer gives the text back unchanged
for key, tokenizer in tokenizers.items():
    bad = sum(tokenizer.decode(tokenizer.encode(line, add_special_tokens=False).ids) != line for line in test[:1000])
    if bad:
        print(f"WARNING {key}: {bad} of 1000 lines do not decode back")
print("decode check done")

# %% 2. Measure
rows = []
for (name, n), tokenizer in tokenizers.items():
    lt_tokens = count_tokens(tokenizer, test)
    flores_lt_tokens = count_tokens(tokenizer, flores_lt)
    flores_en_tokens = count_tokens(tokenizer, flores_en)
    rows.append({
        "variant": name,
        "N": n,
        "chars_per_token": sum(map(len, test)) / lt_tokens,  # Lithuanian, higher = fewer tokens
        "lt_en_ratio": flores_lt_tokens / flores_en_tokens,  # LT tokens per EN token, same sentences
        "en_tokens": flores_en_tokens,  # should not change
        "aligned_pct": 100 * sum(is_aligned(tokenizer, w, s) for w, s in reference) / len(reference),
    })
    print(rows[-1])

results = pd.DataFrame(rows)
results.to_csv("results/results.csv", index=False)
print(results.round(3).to_string(index=False))

# %% 3. Figures: each measurement against N; the original tokenizer is the dashed line
for column, label in [
    ("chars_per_token", "Lithuanian characters per token (higher = better)"),
    ("aligned_pct", "% of words split at stem|ending (higher = better)"),
    ("lt_en_ratio", "Lithuanian / English tokens on FLORES (lower = better)"),
]:
    plt.figure(figsize=(7, 4.5))
    original = results[results.variant == "A_original"][column].iloc[0]
    plt.axhline(original, color="grey", linestyle="--", label="A: original Qwen2.5")
    for name, color in [("B_frequency", "#257de0"), ("C_morphology", "#f47230")]:
        part = results[results.variant == name]
        plt.plot(part.N, part[column], marker="o", color=color, label=name.replace("_", ": "))
    plt.xscale("log")
    plt.minorticks_off()
    plt.xticks(SIZES, [f"{n // 1000}k" for n in SIZES])
    plt.xlabel("new merges added (N)")
    plt.ylabel(label)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"results/{column.replace('_pct', '')}.png", dpi=150)
    plt.close()

# %% 4. Examples: how A, B and C (16,000 merges) split a few words
lines = []
for word in ["namuose", "gyventojų", "valstybės", "nepriklausomybės", "savivaldybėje", "tarptautinių", "pakrantėje"]:
    lines.append(word)
    for key in [("A_original", 0), ("B_frequency", 16000), ("C_morphology", 16000)]:
        ids = tokenizers[key].encode(" " + word, add_special_tokens=False).ids
        pieces = [tokenizers[key].decode([i]) for i in ids]  # half a letter shows as "�"
        lines.append(f"  {key[0]:13s} {len(ids)} tokens: {' | '.join(pieces)}")
with open("results/examples.txt", "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

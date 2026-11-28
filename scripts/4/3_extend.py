# Phase 1, step 3: add N Lithuanian merges to Qwen2.5's tokenizer.
#
#   B (frequency):  continue BPE on Lithuanian text - always merge the most frequent pair
#   C (morphology): the same, but when counting pairs, only count places where the merged token
#                   would NOT cross a stem|ending boundary. So C prefers pieces inside a stem or
#                   inside an ending.
#
# A learned merge is applied everywhere (that's how a BPE tokenizer works), also in C - so C's
# tokens can still cross a boundary in some words. Step 4 measures how often that happens.
#
# Each variant is learned once (16,000 merges); the smaller versions are just its first N merges,
# because BPE learns merges one after another.
#
#   data/tokenizers/B_frequency_1000.json ... data/tokenizers/C_morphology_16000.json
#
# Run from scripts/4:  python -X utf8 3_extend.py

import heapq
import json
import os
from collections import Counter, defaultdict

from tokenizers import Tokenizer
from transformers import AutoTokenizer

BASE = "Qwen/Qwen2.5-0.5B"  # all Qwen2.5 sizes (0.5B-72B) share this tokenizer
SIZES = [1000, 2000, 4000, 8000, 16000]
MIN_COUNT = 3  # ignore words seen fewer than 3 times (typos, rare names)

os.makedirs("data/tokenizers", exist_ok=True)
qwen = AutoTokenizer.from_pretrained(BASE)

# %% 1. Split the training text into words the way Qwen does (its pre-tokenizer)
# Qwen works on bytes: " gyventojų" becomes "ĠgyventojÅ³" (Ġ = the space, Å³ = the two bytes of ų).
counts = Counter()
with open("data/train.txt", encoding="utf-8") as f:
    for line in f:
        counts.update(piece for piece, _ in qwen.backend_tokenizer.pre_tokenizer.pre_tokenize_str(line))
words = [w for w, n in counts.items() if n >= MIN_COUNT]
freq = [counts[w] for w in words]
print(f"{len(counts):,} different words, {len(words):,} seen at least {MIN_COUNT} times")

# %% 2. The stem|ending boundary of each word, as a byte position (stems from step 2)
stem_of = {}
with open("data/stems.tsv", encoding="utf-8") as f:
    for line in f:
        word, stem = line.rstrip("\n").split("\t")
        stem_of[word] = stem


def boundary(word):
    """Byte position of the stem|ending boundary inside a Qwen word, or None if we don't know it."""
    text = qwen.convert_tokens_to_string([word])  # back to normal text, e.g. " gyventojų"
    space = 1 if text.startswith(" ") else 0
    stem = stem_of.get(text[space:].lower())
    if stem is None:
        return None
    return space + len(stem.encode("utf-8"))  # Qwen's tokens are bytes, so count bytes


bounds = [boundary(w) for w in words]
print(f"{sum(b is not None for b in bounds):,} of these words have a known stem|ending boundary")


def qwen_tokens():
    """Every word split into Qwen's current tokens."""
    return [[t.value for t in qwen.backend_tokenizer.model.tokenize(w)] for w in words]


def crossed_share(tokens):
    """Share of words with a known boundary where some token crosses that boundary."""
    crossed = known = 0
    for toks, b in zip(tokens, bounds):
        if b is None:
            continue
        known += 1
        start = 0
        for t in toks:
            if start < b < start + len(t):
                crossed += 1
                break
            start += len(t)
    return crossed / known


# %% 3. The BPE learning loop


def learn_merges(n_merges, use_boundaries):
    tokens = qwen_tokens()

    def pairs_of(i):
        """All neighbouring token pairs in word i, and whether merging them keeps the boundary."""
        result, start, toks = [], 0, tokens[i]
        for j in range(len(toks) - 1):
            end = start + len(toks[j]) + len(toks[j + 1])
            ok = not use_boundaries or bounds[i] is None or not (start < bounds[i] < end)
            result.append(((toks[j], toks[j + 1]), ok))
            start += len(toks[j])
        return result

    # pair_count: how often each pair occurs (only places where merging is ok) -> decides the merge
    # pair_words: which words contain each pair (all places) -> where to apply the merge
    pair_count = Counter()
    pair_words = defaultdict(set)
    for i in range(len(words)):
        for pair, ok in pairs_of(i):
            pair_words[pair].add(i)
            if ok:
                pair_count[pair] += freq[i]

    heap = [(-n, pair) for pair, n in pair_count.items()]  # the most frequent pair comes out first
    heapq.heapify(heap)
    merges = []
    while len(merges) < n_merges and heap:
        n, pair = heapq.heappop(heap)
        if -n != pair_count[pair]:  # outdated entry: the count changed since it was pushed
            if pair_count[pair] > 0:
                heapq.heappush(heap, (-pair_count[pair], pair))
            continue
        merges.append(pair)
        a, b = pair
        for i in list(pair_words[pair]):
            for p, ok in pairs_of(i):  # forget this word's old pairs
                pair_words[p].discard(i)
                if ok:
                    pair_count[p] -= freq[i]
            toks, merged, j = tokens[i], [], 0
            while j < len(toks):  # merge every a+b in the word
                if j < len(toks) - 1 and toks[j] == a and toks[j + 1] == b:
                    merged.append(a + b)
                    j += 2
                else:
                    merged.append(toks[j])
                    j += 1
            tokens[i] = merged
            for p, ok in pairs_of(i):  # count this word's new pairs
                pair_words[p].add(i)
                if ok:
                    pair_count[p] += freq[i]
                    heapq.heappush(heap, (-pair_count[p], p))
        if len(merges) % 2000 == 0:
            text = qwen.convert_tokens_to_string([a + b])
            print(f"  {len(merges):,} merges, latest {text!r} ({-n:,} times)")
    return merges, tokens


# %% 4. Learn B and C, save Qwen's tokenizer + the first N new merges for every N
base = json.loads(qwen.backend_tokenizer.to_str())
first_new_id = 1 + max(max(base["model"]["vocab"].values()), max(t["id"] for t in base["added_tokens"]))


def save_tokenizer(merges, path):
    data = json.loads(qwen.backend_tokenizer.to_str())  # a fresh copy of Qwen's tokenizer
    vocab = data["model"]["vocab"]
    for special in data["added_tokens"]:  # keep <|endoftext|> & co. at their own ids - otherwise the
        vocab[special["content"]] = special["id"]  # library renumbers them after our new tokens
    next_id = first_new_id
    for a, b in merges:
        data["model"]["merges"].append([a, b])  # new merges come after all of Qwen's own
        if a + b not in vocab:
            vocab[a + b] = next_id
            next_id += 1
    Tokenizer.from_str(json.dumps(data)).save(path)
    return next_id - first_new_id  # how many new tokens


print(f"original Qwen tokens cross the boundary in {crossed_share(qwen_tokens()):.1%} of words")
for name, use_boundaries in [("B_frequency", False), ("C_morphology", True)]:
    print(f"learning {name} ...")
    merges, tokens = learn_merges(max(SIZES), use_boundaries)
    print(f"{name}: tokens cross the boundary in {crossed_share(tokens):.1%} of words (training text)")
    for n in SIZES:
        new = save_tokenizer(merges[:n], f"data/tokenizers/{name}_{n}.json")
        print(f"  saved {name}_{n} ({new:,} new tokens)")

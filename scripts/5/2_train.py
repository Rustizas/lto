# Phase 2, step 2: continue training Qwen2.5-0.5B on Lithuanian text, with tokenizer A, B or C.
#
#   A  Qwen2.5's own tokenizer
#   B  + 4,000 frequency merges          (Phase 1: B_frequency_4000)
#   C  + 16,000 morphology-aware merges  (Phase 1: C_morphology_16000)
#
# B and C cut Lithuanian text into about the same number of tokens (3.68 and 3.73 characters per
# token), so what differs between them is where the cuts are, not how many there are.
#
# All three start from the same model and read the same text once. Along the way we measure bits
# per character on text the model has not seen: how many bits it needs per character (lower =
# better). Counting per character, not per token, makes A, B and C comparable.
#
#   results/{A,B,C}.csv    bits per character after 0, 1/16, 1/8, 1/4, 1/2 and all of the text
#   data/models/{A,B,C}/   the trained model and its tokenizer
#
# Run from scripts/5:  python -X utf8 2_train.py C       (on the GPU, ~1-1.5 h on an H100)
#                      python -X utf8 2_train.py C 30    (stop after 30 steps: a quick test)
# Without a GPU it uses tiny settings, only to check that the code runs.

import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

BASE = "Qwen/Qwen2.5-0.5B"
TOKENIZERS = {
    "A": None,  # Qwen's own
    "B": "../4/data/tokenizers/B_frequency_4000.json",
    "C": "../4/data/tokenizers/C_morphology_16000.json",
}
RUN = sys.argv[1]
MAX_STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else None
EOT = 151643  # <|endoftext|>: marks the end of every document
MEASURE_AT = [0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1]  # share of the training text read
LR = 1e-4

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    BLOCK, BATCH, ACCUM = 1024, 16, 8  # 16 x 8 = 128 blocks of 1,024 tokens per step (131k tokens)
    TEST_LINES, TEST_BATCH = None, 16  # None = all test lines
else:
    BLOCK, BATCH, ACCUM = 128, 2, 2  # tiny, only to check the code
    TEST_LINES, TEST_BATCH = 4, 1

torch.manual_seed(0)
os.makedirs("results", exist_ok=True)

# %% 1. Tokenizer and model
qwen = Tokenizer.from_pretrained(BASE)
tokenizer = qwen if TOKENIZERS[RUN] is None else Tokenizer.from_file(TOKENIZERS[RUN])
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).to(device)

# Every new token gets a row in the embedding table: the average of the rows of the Qwen pieces
# it is made of (valstyb = average of val, sty, b). Qwen2.5-0.5B uses the same table to read
# tokens and to predict them, so this covers both.
first_new = qwen.get_vocab_size()  # 151,665: from this id on, the tokens are new
if tokenizer.get_vocab_size() > model.get_input_embeddings().weight.shape[0]:
    model.resize_token_embeddings(tokenizer.get_vocab_size(), mean_resizing=False)
embeddings = model.get_input_embeddings().weight
with torch.no_grad():
    for i in range(first_new, tokenizer.get_vocab_size()):
        pieces = [t.id for t in qwen.model.tokenize(tokenizer.id_to_token(i))]
        embeddings[i] = embeddings[pieces].mean(dim=0)
print(f"{RUN}: {tokenizer.get_vocab_size() - first_new:,} new tokens")

# %% 2. Training text -> token ids -> blocks of BLOCK tokens
with open("data/train.txt", encoding="utf-8") as f:
    docs = [doc for doc in f.read().split("\n\n") if doc]
ids = []
for i in range(0, len(docs), 10_000):
    for e in tokenizer.encode_batch(docs[i:i + 10_000], add_special_tokens=False):
        ids.append(np.array(e.ids + [EOT], dtype=np.int32))
ids = np.concatenate(ids)
chars = sum(map(len, docs))
print(f"{len(docs):,} documents, {chars:,} characters -> {len(ids):,} tokens ({chars / len(ids):.2f} characters per token)")

blocks = ids[: len(ids) // BLOCK * BLOCK].reshape(-1, BLOCK)
order = np.random.default_rng(0).permutation(len(blocks))  # read the blocks in random order
steps = len(blocks) // (BATCH * ACCUM)
if MAX_STEPS:
    steps = min(steps, MAX_STEPS)
print(f"{len(blocks):,} blocks -> {steps:,} steps")


# %% 3. Bits per character on the test texts
def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


tests = {name: read_lines(f"data/test_{name}.txt")[:TEST_LINES] for name in ["fineweb_lt", "flores_lt", "flores_en"]}


@torch.no_grad()
def bits_per_character(lines):
    """Every line is scored on its own, after an <|endoftext|> token (so its first token is
    predicted too): the bits needed for all its tokens, divided by its number of characters.
    Measured in full precision (float32), so small differences between B and C are not rounding."""
    model.eval()
    bits = 0.0
    lines = sorted(lines, key=len)  # lines of similar length in one batch -> less padding
    for i in range(0, len(lines), TEST_BATCH):
        batch = [[EOT] + e.ids for e in tokenizer.encode_batch(lines[i:i + TEST_BATCH], add_special_tokens=False)]
        longest = max(map(len, batch))
        ids = torch.tensor([b + [EOT] * (longest - len(b)) for b in batch], device=device)
        mask = torch.tensor([[1] * len(b) + [0] * (longest - len(b)) for b in batch], device=device)
        logits = model(input_ids=ids, attention_mask=mask).logits
        nats = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
        bits += (nats * mask[:, 1:]).sum().item() / math.log(2)  # padding does not count
    model.train()
    return bits / sum(map(len, lines))


rows = []
train_seconds = 0.0


def measure(step):
    row = {"run": RUN, "step": step, "text_read": step / steps, "tokens_read": step * BATCH * ACCUM * BLOCK,
           "train_hours": train_seconds / 3600}
    for name, lines in tests.items():
        row[f"bpc_{name}"] = bits_per_character(lines)
    rows.append(row)
    pd.DataFrame(rows).to_csv(f"results/{RUN}.csv", index=False)  # saved every time, in case the run stops
    print(row)


# %% 4. Training: every block once; measure at MEASURE_AT
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=steps // 30, num_training_steps=steps)
measure_steps = {round(share * steps) for share in MEASURE_AT}
# On the GPU, torch.compile turns the model into faster code (H100: 3.55 -> 1.96 s per step, same maths).
# Only for training: measuring uses the plain model, because the test lines all have different lengths.
train_model = torch.compile(model) if device == "cuda" else model

model.train()
for step in range(steps):
    if step in measure_steps:
        measure(step)
    start = time.time()
    for micro in range(ACCUM):  # ACCUM small batches add up to one step
        k = (step * ACCUM + micro) * BATCH
        x = torch.from_numpy(blocks[order[k:k + BATCH]]).long().to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = train_model(input_ids=x, labels=x).loss  # predict every next token
        (loss / ACCUM).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    loss = loss.item()  # also waits until the GPU has finished the step, so the time is right
    train_seconds += time.time() - start
    if step % 100 == 0 or step == steps - 1:
        print(f"step {step + 1:,}/{steps:,}  loss {loss:.3f}  {train_seconds / 60:.1f} min")
measure(steps)

# %% 5. Save the model and its tokenizer (not after a quick test)
if MAX_STEPS is None:
    os.makedirs(f"data/models/{RUN}", exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(f"data/models/{RUN}")
    tokenizer.save(f"data/models/{RUN}/tokenizer.json")
    print(f"saved data/models/{RUN}")

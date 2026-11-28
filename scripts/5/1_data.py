# Phase 2, step 1: text for training and testing the language model.
#
#   data/train.txt            ~1.2 GB Lithuanian web text (FineWeb-2), whole documents,
#                             an empty line after each document                -> training
#   data/test_fineweb_lt.txt  4,000 lines of other Lithuanian web text (FineWeb-2 test split) }
#   data/test_flores_lt.txt   2,009 Lithuanian sentences (FLORES-200)                         } -> measuring
#   data/test_flores_en.txt   the same 2,009 sentences in English                             }
#
# The test texts are the ones from Phase 1 (scripts/4/data), so Phase 1's step 1 has to be run first.
#
# Run from scripts/5:  python -X utf8 1_data.py
#                      python -X utf8 1_data.py 5    (only 5 MB of training text, for a quick test)

import os
import random
import re
import sys
import unicodedata

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

TRAIN_MB = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
TEST_LINES = 4000
MAX_TEST_LINE = 2000  # characters; the few longer lines are left out

random.seed(42)
os.makedirs("data", exist_ok=True)


def clean(line):
    line = unicodedata.normalize("NFC", line)  # one code point per letter (ė, not e + dot)
    return re.sub(r"\s+", " ", line).strip()  # single spaces


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


# %% 1. Test texts: the ones from Phase 1
tests = {
    "fineweb_lt": [line for line in read_lines("../4/data/test.txt") if len(line) <= MAX_TEST_LINE][:TEST_LINES],
    "flores_lt": read_lines("../4/data/flores_lt.txt"),
    "flores_en": read_lines("../4/data/flores_en.txt"),
}
for name, lines in tests.items():
    with open(f"data/test_{name}.txt", "w", encoding="utf-8", newline="\n") as out:
        out.write("\n".join(lines) + "\n")
    print(f"test_{name}: {len(lines):,} lines")
held_out = set(tests["fineweb_lt"]) | set(tests["flores_lt"]) | set(tests["flores_en"])

# %% 2. Training text: whole documents from random row groups, as in Phase 1
# (the files are ordered by crawl date, so reading only the first rows would give old pages)
fs = HfFileSystem()
files = fs.glob("datasets/HuggingFaceFW/fineweb-2/data/lit_Latn/train/*.parquet")
parquet = {f: pq.ParquetFile(fs.open(f)) for f in files}
row_groups = [(f, i) for f in files for i in range(parquet[f].num_row_groups)]
random.shuffle(row_groups)

size = n_docs = 0
with open("data/train.txt", "w", encoding="utf-8", newline="\n") as out:
    for f, i in row_groups:
        for doc in parquet[f].read_row_group(i, columns=["text"]).column("text").to_pylist():
            lines = [clean(line) for line in doc.split("\n")]
            lines = [line for line in lines if line and line not in held_out]  # never train on test text
            if lines:
                text = "\n".join(lines)
                out.write(text + "\n\n")
                size += len(text.encode("utf-8")) + 2
                n_docs += 1
        print(f"train: {size / 1e6:.0f} MB, {n_docs:,} documents")
        if size >= TRAIN_MB * 1e6:
            break

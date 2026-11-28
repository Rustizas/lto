# Phase 1, step 1: get the text data.
#
#   data/train.txt      ~300 MB Lithuanian web text (FineWeb-2)         -> learn the new merges
#   data/test.txt       ~20 MB other Lithuanian web text (FineWeb-2 test) -> measure
#   data/flores_lt.txt  2,009 Lithuanian sentences (FLORES-200)  } the same sentences in two
#   data/flores_en.txt  2,009 English sentences                  } languages -> LT/EN token ratio
#   data/ud/*.conllu    Lithuanian UD treebank ALKSNIS: words with human-made base forms
#
# Run from scripts/4:  python -X utf8 1_data.py

import os
import random
import re
import tarfile
import unicodedata
import urllib.request

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

TRAIN_MB = 300
TEST_MB = 20
MIN_LINE_LENGTH = 30  # shorter lines are mostly menus, buttons, dates

random.seed(42)
os.makedirs("data/ud", exist_ok=True)


def clean(line):
    line = unicodedata.normalize("NFC", line)  # one code point per letter (ė, not e + dot)
    return re.sub(r"\s+", " ", line).strip()  # single spaces


# %% 1. Training text: random row groups from the six FineWeb-2 files
# Each parquet file is split into row groups of 1,000 documents, and the rows are ordered by
# crawl date. Reading only the first rows would give 2013-2014 pages, so we pick random row groups.
fs = HfFileSystem()
files = fs.glob("datasets/HuggingFaceFW/fineweb-2/data/lit_Latn/train/*.parquet")
parquet = {f: pq.ParquetFile(fs.open(f)) for f in files}
row_groups = [(f, i) for f in files for i in range(parquet[f].num_row_groups)]
random.shuffle(row_groups)
print(len(row_groups), "row groups in", len(files), "files")

seen = set()  # skip duplicate lines (cookie notices, menus, ...)
size = 0
with open("data/train.txt", "w", encoding="utf-8", newline="\n") as out:
    for f, i in row_groups:
        docs = parquet[f].read_row_group(i, columns=["text"]).column("text").to_pylist()
        for doc in docs:
            for line in doc.split("\n"):
                line = clean(line)
                if len(line) >= MIN_LINE_LENGTH and line not in seen:
                    seen.add(line)
                    out.write(line + "\n")
                    size += len(line.encode("utf-8")) + 1
        print(f"train: {size / 1e6:.0f} MB")
        if size >= TRAIN_MB * 1e6:
            break

# %% 2. Test text: the FineWeb-2 test split (other documents), without lines seen in training
path = hf_hub_download("HuggingFaceFW/fineweb-2", "data/lit_Latn/test/000_00000.parquet", repo_type="dataset")
docs = pq.read_table(path, columns=["text"]).column("text").to_pylist()
random.shuffle(docs)

size = 0
with open("data/test.txt", "w", encoding="utf-8", newline="\n") as out:
    for doc in docs:
        for line in doc.split("\n"):
            line = clean(line)
            if len(line) >= MIN_LINE_LENGTH and line not in seen:
                seen.add(line)
                out.write(line + "\n")
                size += len(line.encode("utf-8")) + 1
        if size >= TEST_MB * 1e6:
            break
print(f"test: {size / 1e6:.0f} MB")

# %% 3. FLORES-200: 2,009 sentences (dev + devtest) in Lithuanian and English
if not os.path.exists("data/flores200.tar.gz"):
    urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz", "data/flores200.tar.gz")
with tarfile.open("data/flores200.tar.gz") as tar:
    for lang, code in [("lt", "lit_Latn"), ("en", "eng_Latn")]:
        lines = []
        for part in ["dev", "devtest"]:
            text = tar.extractfile(f"./flores200_dataset/{part}/{code}.{part}").read().decode("utf-8")
            lines += [clean(line) for line in text.splitlines()]
        with open(f"data/flores_{lang}.txt", "w", encoding="utf-8", newline="\n") as out:
            out.write("\n".join(lines) + "\n")
        print(f"flores_{lang}: {len(lines)} sentences")

# %% 4. UD treebank ALKSNIS (CC BY-SA 4.0): annotators wrote the base form of every word
for part in ["train", "dev", "test"]:
    url = f"https://raw.githubusercontent.com/UniversalDependencies/UD_Lithuanian-ALKSNIS/master/lt_alksnis-ud-{part}.conllu"
    urllib.request.urlretrieve(url, f"data/ud/{part}.conllu")
print("UD treebank downloaded")

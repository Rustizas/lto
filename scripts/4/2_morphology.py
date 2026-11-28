# Phase 1, step 2: where do Lithuanian words split into stem|ending?
#
#   data/stems.tsv      word -> stem for words in the training text (spaCy base forms)
#                       -> used to build variant C
#   data/reference.tsv  word -> stem for words in the UD treebank test part (human base forms)
#                       -> used only to measure, never to build anything
#
# Stem = the common start of all forms of the same base word (lemma), if it has at least 3 forms:
#   namai, namų, namams, namuose -> "nam", so namuose = nam|uose
# Comparing a word only with its lemma is not enough: gerovės vs gerovė would give gerovė|s.
#
# Run from scripts/4:  python -X utf8 2_morphology.py

import os
import re
from collections import Counter, defaultdict

import spacy

TOP_WORDS = 200_000  # lemmatize only the most frequent words; they cover almost all of the text
MIN_FORMS = 3


def stems_from_lemmas(lemma_of):
    """lemma_of: word -> lemma. Returns word -> stem for lemmas with at least MIN_FORMS forms."""
    forms = defaultdict(set)
    for word, lemma in lemma_of.items():
        forms[lemma].update([word, lemma])  # the lemma itself is also a form
    stem_of = {}
    for lemma, words in forms.items():
        if len(words) >= MIN_FORMS:
            stem = os.path.commonprefix(list(words))
            for word in words:
                if word in lemma_of and 0 < len(stem) < len(word):  # a real split inside the word
                    stem_of[word] = stem
    return stem_of


def save(stem_of, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for word, stem in sorted(stem_of.items()):
            f.write(f"{word}\t{stem}\n")


def show(stem_of, words):
    return [f"{stem_of[w]}|{w[len(stem_of[w]):]}" for w in words if w in stem_of]


EXAMPLES = ["namų", "gyventojų", "valstybės", "nepriklausomybės", "šalių", "metų", "buvo"]

# %% 1. Count the words in the training text
words = Counter()
with open("data/train.txt", encoding="utf-8") as f:
    for line in f:
        words.update(w.lower() for w in re.findall(r"[^\W\d_]+", line))  # letters only
print(f"{len(words):,} different words")

# %% 2. Base forms with spaCy's Lithuanian model (the parser and NER are not needed)
nlp = spacy.load("lt_core_news_sm", disable=["parser", "ner"])
top = [w for w, _ in words.most_common(TOP_WORDS)]
lemma_of = {}
for doc in nlp.pipe(top, batch_size=2000):
    if len(doc) == 1:
        lemma_of[doc.text] = doc[0].lemma_.lower()
print(f"lemmatized {len(lemma_of):,} words; they cover {sum(words[w] for w in top) / sum(words.values()):.1%} of the text")

stem_of = stems_from_lemmas(lemma_of)
save(stem_of, "data/stems.tsv")
print(f"{len(stem_of):,} words got a stem|ending split, e.g. {show(stem_of, EXAMPLES)}")

# %% 3. Reference from the UD treebank: the same rule, but with human-made base forms


def read_conllu(path):
    """(word, lemma) pairs from a .conllu file, lower-cased, letters-only words."""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) == 10 and cols[0].isdigit() and cols[1].isalpha():
                pairs.append((cols[1].lower(), cols[2].lower()))
    return pairs


# collect forms from the whole treebank, so each lemma shows as many forms as possible
ud_lemma_of = {}
for part in ["train", "dev", "test"]:
    ud_lemma_of.update(read_conllu(f"data/ud/{part}.conllu"))
test_words = {word for word, _ in read_conllu("data/ud/test.conllu")}
reference = {w: s for w, s in stems_from_lemmas(ud_lemma_of).items() if w in test_words}
save(reference, "data/reference.tsv")
print(f"reference: {len(reference):,} treebank test words with a split, e.g. {show(reference, EXAMPLES)}")

# %% 4. How often does spaCy (used for C) agree with the treebank (used for measuring)?
both = [w for w in reference if w in stem_of]
same = sum(stem_of[w] == reference[w] for w in both)
print(f"spaCy stems agree with the treebank on {same:,} of {len(both):,} shared words ({same / len(both):.0%})")

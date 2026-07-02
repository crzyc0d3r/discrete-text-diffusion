"""A tiny toy corpus of grammatical sentences over a small vocabulary.

The sentences follow a fixed template so a simple denoiser can learn the local
co-occurrence statistics that let it fill masked positions correctly.
"""

from __future__ import annotations

import itertools

MASK = "[MASK]"

SUBJECTS = ["the cat", "the dog", "a bird", "the child"]
VERBS = ["chased", "watched", "found", "ignored"]
OBJECTS = ["the ball", "the mouse", "a leaf", "the toy"]
ADVERBS = ["quietly", "quickly", "again", "today"]


def sentences() -> list[list[str]]:
    """All template sentences as lists of word tokens (each phrase is one token)."""
    out = []
    for s, v, o, a in itertools.product(SUBJECTS, VERBS, OBJECTS, ADVERBS):
        out.append([s, v, o, a])
    return out


def vocabulary() -> list[str]:
    vocab = {MASK}
    for sent in sentences():
        vocab.update(sent)
    return sorted(vocab)

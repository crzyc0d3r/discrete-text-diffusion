"""A minimal position-and-context denoiser for discrete text diffusion.

This is the "unmask" model at the heart of a diffusion language model, stripped
to its essence. Instead of a transformer, we estimate, for every masked position,
a categorical distribution over the vocabulary conditioned on:

    * the position in the sequence, and
    * the tokens currently visible at the other positions (bidirectional context).

Counts are gathered from clean training sentences. This makes the whole thing a
transparent, CPU-only stand-in for the bidirectional denoiser that a real dLLM
learns with gradient descent, while keeping the same interface: given a partially
masked sequence, predict a full distribution over each masked slot.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from corpus import MASK


class ContextDenoiser:
    def __init__(self, vocab: list[str], seq_len: int) -> None:
        self.vocab = vocab
        self.index = {w: i for i, w in enumerate(vocab)}
        self.seq_len = seq_len
        self.V = len(vocab)
        # pos_counts[p][token] : marginal frequency of `token` at position p
        self.pos_counts = [defaultdict(float) for _ in range(seq_len)]
        # pair_counts[(p, q, ctx_token)][token] : how often `token` appears at p
        # when `ctx_token` is seen at position q.
        self.pair_counts: dict[tuple[int, int, str], defaultdict] = defaultdict(
            lambda: defaultdict(float)
        )

    def fit(self, corpus: list[list[str]]) -> "ContextDenoiser":
        for sent in corpus:
            for p in range(self.seq_len):
                self.pos_counts[p][sent[p]] += 1.0
                for q in range(self.seq_len):
                    if p == q:
                        continue
                    self.pair_counts[(p, q, sent[q])][sent[p]] += 1.0
        return self

    def predict(self, seq: list[str], pos: int) -> np.ndarray:
        """Categorical distribution over the vocabulary for masked `pos`."""
        scores = np.ones(self.V, dtype=np.float64)  # Laplace smoothing
        # Start from the positional marginal.
        for tok, c in self.pos_counts[pos].items():
            scores[self.index[tok]] += c
        # Multiply in evidence from every currently-visible context token.
        for q in range(self.seq_len):
            if q == pos or seq[q] == MASK:
                continue
            ctx = self.pair_counts.get((pos, q, seq[q]))
            if not ctx:
                continue
            factor = np.ones(self.V, dtype=np.float64)
            for tok, c in ctx.items():
                factor[self.index[tok]] += c
            scores *= factor
        scores[self.index[MASK]] = 0.0  # never predict the mask token
        total = scores.sum()
        return scores / total if total > 0 else scores

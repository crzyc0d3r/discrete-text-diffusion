"""Discrete text diffusion: forward masking and iterative parallel denoising.

Autoregressive models generate one token at a time, left to right. A diffusion
language model instead starts from a fully masked sequence and unmasks tokens in
parallel over a handful of refinement steps, using bidirectional context at every
step. This module implements both halves of that loop on toy sequences:

    * forward process  : progressively replace tokens with [MASK]
    * reverse process  : predict all masked slots, then commit only the most
                         confident ones (confidence-aware parallel decoding)
"""

from __future__ import annotations

import numpy as np

from corpus import MASK
from denoiser import ContextDenoiser


def forward_mask(seq: list[str], frac: float, rng: np.random.Generator) -> list[str]:
    """Replace a `frac` fraction of positions with the mask token."""
    n = len(seq)
    k = max(1, int(round(frac * n)))
    positions = rng.choice(n, size=k, replace=False)
    out = list(seq)
    for p in positions:
        out[p] = MASK
    return out


def denoise(
    denoiser: ContextDenoiser,
    seq: list[str],
    steps: int,
    rng: np.random.Generator,
    greedy: bool = True,
    verbose: bool = False,
) -> list[str]:
    """Reverse diffusion with confidence-aware parallel unmasking.

    At each step every masked position gets a fresh prediction from the current
    (partially filled) sequence. We commit the highest-confidence positions this
    round and leave the rest masked, so later steps benefit from the tokens just
    revealed. This is the parallel analogue of left-to-right decoding.
    """
    current = list(seq)
    for step in range(steps):
        masked = [i for i, t in enumerate(current) if t == MASK]
        if not masked:
            break

        best_tok: dict[int, str] = {}
        confidence: dict[int, float] = {}
        for pos in masked:
            dist = denoiser.predict(current, pos)
            if greedy:
                choice = int(np.argmax(dist))
            else:
                choice = int(rng.choice(len(dist), p=dist))
            best_tok[pos] = denoiser.vocab[choice]
            confidence[pos] = float(dist[choice])

        # How many to commit this round: reveal remaining slots evenly across the
        # remaining steps, but always at least one.
        remaining_steps = steps - step
        n_commit = max(1, int(np.ceil(len(masked) / remaining_steps)))
        order = sorted(masked, key=lambda p: confidence[p], reverse=True)
        for pos in order[:n_commit]:
            current[pos] = best_tok[pos]

        if verbose:
            print(f"  step {step + 1}: committed {n_commit} -> {' '.join(current)}")

    return current


def build_denoiser() -> ContextDenoiser:
    from corpus import sentences, vocabulary

    corpus = sentences()
    seq_len = len(corpus[0])
    return ContextDenoiser(vocabulary(), seq_len).fit(corpus)

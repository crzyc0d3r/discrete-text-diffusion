"""Run the full diffusion loop on toy sentences and measure recovery accuracy.

Two things are demonstrated:
1. Unconditional generation from a fully masked sequence.
2. The value of iterative confidence-aware decoding: revealing the most
   confident tokens first, over several steps, beats trying to unmask
   everything in a single pass.
"""

from __future__ import annotations

import numpy as np

from corpus import MASK, sentences
from diffusion import build_denoiser, denoise, forward_mask


def accuracy(pred: list[str], truth: list[str]) -> float:
    return sum(p == t for p, t in zip(pred, truth)) / len(truth)


def sweep_steps(denoiser, corpus, seed=0, frac=0.75, trials=200):
    """Compare 1-step (all-at-once) vs multi-step parallel decoding."""
    rng = np.random.default_rng(seed)
    results = {}
    for steps in (1, 2, 4):
        total = 0.0
        for _ in range(trials):
            truth = corpus[rng.integers(len(corpus))]
            noisy = forward_mask(truth, frac=frac, rng=rng)
            filled = denoise(denoiser, noisy, steps=steps, rng=rng, greedy=True)
            total += accuracy(filled, truth)
        results[steps] = total / trials
    return results


def main() -> None:
    denoiser = build_denoiser()
    corpus = sentences()
    seq_len = len(corpus[0])
    rng = np.random.default_rng(7)

    print("=" * 64)
    print("Unconditional generation from a fully masked sequence")
    print("=" * 64)
    for _ in range(3):
        blank = [MASK] * seq_len
        out = denoise(denoiser, blank, steps=4, rng=rng, greedy=False, verbose=True)
        print("  ->", " ".join(out), "\n")

    print("=" * 64)
    print("Denoising steps vs recovery accuracy (75% of tokens masked)")
    print("=" * 64)
    res = sweep_steps(denoiser, corpus)
    for steps, acc in res.items():
        label = "all-at-once" if steps == 1 else f"{steps} parallel steps"
        print(f"  {label:20s}: {acc:6.1%} tokens recovered")
    print(
        "\nMore refinement steps let early confident tokens condition the harder\n"
        "positions, which is why iterative parallel decoding beats a single pass."
    )


if __name__ == "__main__":
    main()

"""Checks on the forward/reverse diffusion loop."""

import numpy as np

from corpus import MASK, sentences
from diffusion import build_denoiser, denoise, forward_mask


def test_forward_mask_inserts_masks():
    rng = np.random.default_rng(0)
    seq = ["the cat", "chased", "the ball", "quietly"]
    noisy = forward_mask(seq, frac=0.5, rng=rng)
    assert noisy.count(MASK) >= 1
    assert len(noisy) == len(seq)


def test_denoise_removes_all_masks():
    denoiser = build_denoiser()
    rng = np.random.default_rng(1)
    seq_len = len(sentences()[0])
    out = denoise(denoiser, [MASK] * seq_len, steps=4, rng=rng)
    assert MASK not in out
    assert len(out) == seq_len


def test_multistep_beats_single_step():
    denoiser = build_denoiser()
    corpus = sentences()
    rng = np.random.default_rng(2)

    def avg(steps):
        total = 0.0
        for _ in range(150):
            truth = corpus[rng.integers(len(corpus))]
            noisy = forward_mask(truth, frac=0.75, rng=rng)
            filled = denoise(denoiser, noisy, steps=steps, rng=rng, greedy=True)
            total += sum(p == t for p, t in zip(filled, truth)) / len(truth)
        return total / 150

    assert avg(4) >= avg(1)


if __name__ == "__main__":
    test_forward_mask_inserts_masks()
    test_denoise_removes_all_masks()
    test_multistep_beats_single_step()
    print("all tests passed")

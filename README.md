# discrete-text-diffusion

A CPU-only, from-scratch demo of how a **diffusion language model** generates
text: start from a fully masked sequence and unmask tokens in parallel over a
few refinement steps, using bidirectional context at every step. Everything runs
in numpy on a toy corpus, so you can watch the mechanism instead of a
GPU-hungry black box.

## Why diffusion for text?

Autoregressive models (the standard GPT-style approach) emit one token at a time,
left to right. Every token forces the full model weights through GPU memory for a
tiny amount of compute, which makes generation **memory-bandwidth bound**.

A diffusion LLM flips this. It begins with a fully masked sequence and, at each
step, predicts *all* the masked positions at once using attention that looks both
left and right. That makes the work **compute-bound**, which is exactly where
modern accelerators are efficient. This repo reproduces the core generation
mechanic on tiny sequences.

## The two processes

**Forward (masking).** Take a clean sentence and progressively replace tokens
with a special `[MASK]` symbol. This is the noising process.

**Reverse (denoising).** Given a partially masked sequence, a denoiser predicts a
distribution over the vocabulary for every masked slot. We then commit only the
**most confident** slots this round and leave the rest masked, so the next step
gets to condition on the tokens just revealed. Repeating this a few times is the
diffusion sampling loop, and it is the parallel counterpart of left-to-right
decoding (confidence-aware parallel decoding).

The denoiser here is deliberately not a transformer. It is a transparent
count-based model that estimates, for each position, a categorical distribution
conditioned on the tokens currently visible elsewhere in the sequence. That keeps
the interface identical to a real dLLM's bidirectional denoiser while staying
readable and instant to "train."

## What the demo shows

- Unconditional generation: hand it `[MASK] [MASK] [MASK] [MASK]` and watch a
  grammatical sentence emerge over 4 steps.
- A steps-vs-accuracy sweep: recovering 75%-masked sentences with 4 parallel
  steps beats trying to unmask everything in a single pass, because early
  confident tokens condition the harder positions.

## Code map

| File | Purpose |
|------|---------|
| `corpus.py` | Toy template corpus (subject / verb / object / adverb) and the vocabulary, including the `[MASK]` token. |
| `denoiser.py` | `ContextDenoiser` — count-based bidirectional denoiser: `fit` on clean sentences, `predict` a distribution for a masked position. |
| `diffusion.py` | `forward_mask` (noising) and `denoise` (confidence-aware parallel reverse loop). |
| `demo.py` | Generation samples plus the steps-vs-accuracy comparison. |
| `test_diffusion.py` | Checks masking, full unmasking, and that multi-step beats single-step. |

## Diffusion loop

```mermaid
flowchart LR
    C[Clean sentence] -->|forward mask| N[Masked sequence]
    N --> P[Predict all masked slots]
    P --> K[Commit most confident slots]
    K -->|still masked?| P
    K -->|done| O[Final sequence]
```

## Run it

```bash
pip install -r requirements.txt
python demo.py
python test_diffusion.py   # or: pytest
```

## Related open-source work

Real discrete diffusion language models this demo abstracts:
[LLaDA](https://github.com/ML-GSAI/LLaDA),
[Dream 7B](https://github.com/HKUNLP/Dream), and
[block diffusion / BD3-LM](https://github.com/kuleshov-group/bd3lms).
This repository is an educational reimplementation of the generation mechanic,
not a port of any of them.

# Prereg: embedding decomposition and scoring-rule grid

Status: written 26 Nov 2026 before any embedding is dumped. Scripts `hpc_next/25_embed.sbatch` (GPU dump), `25b_embed_analyse.py` (tests E1, E2, E4), `25c_score_grid.py` (E5, CPU grid).

## Question
LSE-C style confidence is median(curve) minus min(curve). Is the Japanese deficit in the minimum (the judge finds weaker agreement at the true offset) or in the floor (distances away from the true offset are smaller, a flatter curve)? Which stream's embeddings are less distinctive over time in Japanese? Does a different post-hoc confidence rule remove the gap without losing swap discrimination?

## Data
Per-window SyncNet v2 (fix/extract.py) and StableSyncNet (25_embed_dump.py) embeddings for r076, r100, r132 of the 577-clip sample, headline exclusions.

## Tests (r100 unless stated; en SD units; speaker bootstrap within language, 2,000 draws)
- E1 decomposition: gap(conf) = gap(dmed) minus gap(dmin). Prediction: for SyncNet more than half of the ja gap comes from dmed (flat curve, a salience effect), not from dmin. If dmin carries more than half, the judge sees genuinely worse audio-visual agreement in Japanese.
- E2 stream distinctiveness: cv and ca are mean distances between a stream's own embeddings 1 to 15 windows apart. Regress z(conf) on language, then add cv, ca, both. Mediated share = 1 minus coefficient ratio. Prediction: cv mediates more of the ja gap than ca (the visual stream is less distinctive in Japanese). r076 and r132 test whether speed changes cv (the H1 dose response would then work through visual distinctiveness).
- E4 silence: conf from speech-active windows (RMS above the clip's 40th percentile) vs quiet windows. If the ja gap is at least 30% smaller in active windows, pauses and low-energy speech explain part of it.
- E5 rule grid (exploratory search, confirmatory hold-out): 216 rules per judge and metric (offset range, pooling, windows, curve normalisation). Rules are chosen on speaker half A (Pareto on ja rejection at 1% swap false accepts vs mean swap AUC) and only half B numbers are reported. A rule counts as a fix candidate if on half B ja rejection at 1% FA drops by >= 10 points against LSE-C with swap AUC not lower by more than 0.02.

## Not claimed
E2 is a mediation regression, not a causal test. The causal counterpart is the stream-perturbation arm.

## Budget
About 1.5 GPU-h on a 24 GB slice; grid about 1 to 2 CPU-h on 8 cores.

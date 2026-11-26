# Prereg: where inside each judge the language-linked confidence loss arises

Status: written 26 Nov 2026, before any HPC run of this arm. A 175-clip TalkVid pilot of I1, I2 and I5 (SyncNet v2 only, cloud CPU) is exploratory and is reported separately in `PILOT.md`; it does not count as confirmation. Scripts: `hpc_next/30_*`, `31_*`, `32_*`, `33_*`, shared code `hpc_next/internals_lib.py`. Design notes and component table: `ARCHITECTURE.md`.

## Question
The judges see Japanese clips that are in sync but give them lower confidence (SyncNet 1.5 to 1.7 English SD, StableSyncNet 0.65 SD, Synchformer about 0.1 SD on p(0 s)). Which internal quantity carries this deficit: the size of the visual or audio signal the encoders produce, a static offset between the two embedding clouds, or the quality of the audio-visual agreement itself? At which layer does it appear? Does the Synchformer number hide a gap?

## Score geometry (exact, used by every test)
For lag-curve judges with per-window embeddings v_t, a_t, per-clip means and residuals:
- Euclidean (SyncNet): mean_t ||v_t - a_{t+tau}||^2 = S + sv^2 + sa^2 - 2 C(tau). S = static offset, sv and sa = dynamic energy of each stream, C = dynamic cross-covariance. Only C depends on the lag.
- Cosine (StableSyncNet, Wav2Lip expert, AV-HuBERT): mean_t (1 - v_t . a_{t+tau}) = 1 - mu_v . mu_a - C(tau), with sv^2 = 1 - ||mu_v||^2 (spread on the sphere).
- So confidence = (visual energy) x (audio energy) x (evidence quality kappa = peak minus median normalised cross-correlation), compressed by sqrt(D) in the Euclidean case. Positive control (`synth_control.py`, synthetic streams): halving sv, sa or rho, or raising S, is recovered in that factor only (planted 0.69 in log units, recovered 0.69 to 0.72, other factors within 0.07).

## Data
577-clip TalkVid study set (`results_hpc/judge_sample.csv`), headline exclusions, versions r100, r076, r132 on `WORK/versions`. Speaker bootstrap within language, 2,000 draws, seed 0. Gap = (mean en - mean l2) / SD en. Primary language ja; ko, zh, hi secondary.

## Tests and decision rules
I1 Factor gaps (SyncNet v2, StableSyncNet). en minus ja in log sv, log sa, log kappa, log D. Descriptive.

I2 Factor interventions (the causal step: set one factor of each Japanese clip to the English median and rescore with the judge's exact rule). Share of the ja gap removed:
- gain_v, gain_a, gain_va (energy), centre and static_en (static offset), ncc (energy-free evidence).
- Control gain_rand (random English-like visual gain): must remove less than 0.15 of the gap, else the energy arm is uninterpretable.
- Reading. M-energy if gain_va removes >= 0.5 (CI lower bound > 0.25). M-static if centre or static_en removes >= 0.3. M-evidence if gain_va removes < 0.3 and ncc keeps >= 0.7 of the gap. Anything else: mixed, report shares.
- Any arm proposed later as a fix must keep same-language swap AUC within 0.02 of raw.

I3 Speed route. For r132 and r076 vs r100 (paired), the share of the confidence change that goes away when the sped-up clip's visual energy is set back to its r100 value. Prediction under M-energy: >= 0.5. If < 0.3, H1 (speed raises scores) works through evidence quality, not signal size.

I4 Motion-gain transfer function (all judges). Pixel intervention x' = L + alpha (x - L) on the lower face, L = 9-frame moving average, alpha in {0, 0.5, 1, 1.5}; audio and timing untouched, so every version is in sync. This is dose-exact at the input, unlike the mouth warp (nominal 1.4, achieved 1.11).
- Positive control: alpha = 0 must lower each judge's mean score by at least half of the in-sync minus swap difference; a judge that fails is reported as insensitive to the manipulation, not as robust.
- Elasticity e = d log score / d log alpha over alpha 0.5 to 1.5 (Synchformer: d margin / d log alpha). Prediction: e >= 0.5 for SyncNet, StableSyncNet and Wav2Lip expert (one linear temporal filter on raw pixels feeds everything); e smaller for Synchformer (deep space-time attention with LayerNorm). Kill: if Synchformer e is within 0.1 of SyncNet's, front-end depth does not explain the H5 ranking.
- Equivalent gain: the alpha at which English matches the Japanese mean. If it is far below the measured ja/en lip-speed ratio (MediaPipe), motion size cannot explain the gap at the measured motion difference.

I5 Layerwise information ceiling (SyncNet v2). Ridge CCA (8 components, PCA 64) between visual and audio features at: input (mouth pixels vs MFCC window), conv1 vs MFCC, conv stack, final; plus the same for a random-init SyncNet (architecture prior). Fit on English speaker half A, size matched to Japanese half A; evaluate kappa_CCA on half B of each language.
- Layer of loss: the first layer where ja/en kappa ratio drops by >= 0.15 below the input ratio.
- Projection mismatch test: if a ja-fit CCA gives ja >= 80% of en-fit-on-en kappa at that layer while en-fit gives < 65%, the evidence is there but projected badly (adaptation can fix it). If neither recovers, the evidence is missing at that layer (the encoder must change).

I6 Synchformer metric check (LRS3 and AudioSet checkpoints). All 21 logits saved. Gap for p(0 s) (what judges.csv holds), p(+0.2 s) (measured zero point), the margins m0 and mzp, entropy and near-mass. If |gap(mzp)| exceeds |gap(p0)| by >= 0.2 SD, the small Synchformer gap is masked by the prior lean and the ceiling of a probability.

I7 Synchformer depth and attention. Logit lens after the input and each block; OFF-token attention mass on visual vs audio tokens per layer. Descriptive; reported per language.

I8 Synchformer interventions before the input LayerNorm: visual or audio residual gain 0.5 and 2, visual gain 0 and segment shuffle (positive controls: margin must fall), static patching to the English mean. Prediction: |mean change in mzp| for visual gain 0.5 vs 2 is small (LayerNorm removes per-token scale but not the dynamic-vs-static split, so the prediction is uncertain; both outcomes are informative). dgap for static_en tests whether identity or recording statistics carry the Synchformer gap.

I9 AV-HuBERT layer sweep (base en, base vox, base ja, large VSR). Lag-curve score at every encoder layer. A layer counts as language-robust if the ja gap CI includes 0 and its swap AUC is within 0.02 of the last layer's. avh_base_ja vs avh_base_en at each depth tests training language inside one architecture.

## Not claimed
Correlations of factors with lip speed are descriptive. Causal claims come only from I2, I3, I4 and I8, which change one quantity with the rest fixed. Embedding-space interventions (I2, I8) are causal for the scoring stage only; I4 is causal for the whole judge.

## Budget [estimate]
30: ~2 GPU-h (24 GB slice). 31: ~2 GPU-h. 32: ~3 GPU-h. 33: ~5 GPU-h. Analysis CPU < 1 h each. Total ~12 GPU-h on rtx slices, all independent except 33 reads 30's SyncNet gain table.

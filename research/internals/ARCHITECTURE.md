# Judge internals: what each part was built for, and where a language gap can enter

Written 26 Nov 2026 from the judges' own source (joonson/syncnet_python, bytedance/LatentSync, v-iashin/Synchformer, facebookresearch/av_hubert) and from how this project calls them (`hpc_next/08_judges.sbatch`, `judges_extra.py`). Tests: `PREREG_INTERNALS.md`. Pilot numbers: `PILOT.md`.

## 1. System
```
YouTube clip -> 25 fps, 16 kHz -> S3FD face track -> 224 crop (BGR) ----+--> judge -> score -> filter (keep if score >= cutoff)
                                                    \-> audio wav ------+
cutoff: LatentSync keeps LSE-C >= 3; our audit uses the 10th percentile of English
```

## 2. Inside each judge, as we run it
```
SyncNet v2 (LRS2, BBC English; 0.2 s windows)
  video 5 frames x 224x224 RGB(BGR) -> Conv3d k=(5,7,7)  <- the ONLY temporal kernel; all motion is read here, linearly
     -> BN, ReLU, pool -> 4 x Conv3d k=(1,3,3) (per frame) -> Conv3d (1,6,6) -> 512 -> fc 512 -> fc 1024 = v_t (no norm)
  audio MFCC 13 x 20 (0.2 s; c0 = log energy) -> 6 x Conv2d -> 512 -> fc -> 1024 = a_t (no norm)
  score: d(tau) = mean_t ||v_t - a_{t+tau}||, tau in +-15, zero-padded;  LSE-C = median_tau d - min_tau d

StableSyncNet (LatentSync; VoxCeleb2 + HDTF, ~53% English; 0.64 s windows)
  video 16 frames stacked on channels (48 x 128 x 256, lower half)  <- time mixed in the first conv, linearly
     -> 8 ResNet stages with GroupNorm, 2 self-attention stages -> 2048 -> L2 normalise
  audio mel 80 x 52 -> 7 ResNet stages (2 attention) -> 2048 -> L2 normalise
  trained with BCE on cosine similarity; scored by us as LSE-C over cosine distance (RGB expected, BGR given: S5 in PREREG_STREAMS)

Synchformer (LRS3 or AudioSet; 14 segments x 0.64 s = 4.8 s; frozen extractors)
  video 16-frame segments -> MotionFormer (ViT-B, divided space-time attention, tubelets of 2 frames) -> 8 tokens/segment
  audio log-mel 128 -> AST -> 6 tokens/segment ; vproj, aproj (768)
  -> LayerNorm per token (vis_in_lnorm, aud_in_lnorm) -> [OFF, 112 vis, MOD, 84 aud] + learned pos emb
  -> 3 transformer blocks -> ln_f -> OFF token -> linear -> 21 offset logits (-2 s .. +2 s, 0.2 s grid)
  our score: p(class 0 s); the model's own zero point sits at +0.2 s (measured, see memory note)

AV-HuBERT judges (LRS3 / VoxCeleb2 / ReazonSpeech Japanese)
  video 88x88 gray mouth ROI -> Conv3d k=(5,7,7) (the only temporal kernel) -> ResNet-18 per frame
  audio 26 log filterbanks x 4 stacked, layer norm ; concat fusion (other modality zeroed) -> 12 or 24 layers
  we read the last layer of two unimodal passes, cosine lag curve as LSE-C (layer choice untuned)
```
Dead or odd in our use: the Synchformer head is read at one class out of 21 (the rest of the posterior is thrown away); the AV-HuBERT encoder was trained for cluster prediction, never for sync, and only its last layer is read; StableSyncNet gets BGR where it was trained on RGB.

## 3. Component table
| Component | Built for | Our use | Verdict | Lever (cost) |
|---|---|---|---|---|
| SyncNet distance score (median minus min of Euclidean curve) | rank offsets of one clip | compare confidence across clips and languages | (e) structurally limiting: depth = sv x sa x kappa / sqrt(D), so signal size and agreement are mixed into one number | score with the energy-free factor kappa (ncc) or a per-clip whitened CCA (zero training; I2) |
| Single linear temporal kernel on raw pixels (SyncNet, AV-HuBERT conv1; StableSyncNet channel stacking) | cheap motion features on frontal English broadcast faces | every face, every language | (d) mistuned: response is proportional to pixel motion amplitude, so small articulators give small embeddings | amplitude-normalised temporal front end (divisive normalisation over time, phase or flow features), or deep space-time attention (I4 measures elasticity first) |
| Unnormalised 1024-d embeddings (SyncNet) | contrastive margin training | cross-clip comparison | (d) energy enters the score directly | normalise per clip; measured share in I2 |
| L2 normalisation (StableSyncNet, AVH) | stable cosine training | same | (c) removes global scale, keeps the spread on the sphere (sv = 1 - anisotropy) | report sphere spread as a factor (I1) |
| Synchformer input LayerNorm | stabilise transformer input | same | (c) per-token scale removed; dynamic vs static split kept | gain intervention before the norm (I8) |
| Synchformer 21-way softmax read at 0 s | offset classification with a prior | a confidence for in-sync clips | (e) the reported number mixes the prior lean (+0.2 s) and saturation (64% of English clips have p(0 s) < 0.01) | read margins or the full posterior (I6, needs logits; now saved) |
| AV-HuBERT last-layer readout | masked cluster prediction | sync | (d) unknown fit; free variable | layer sweep (I9) |
| Training data (English 100% SyncNet, Synchformer LRS3; ~53% StableSyncNet) | English benchmarks | 5 languages | (d) suspected; ja-FT barely moved StableSyncNet (one seed) | ja vs en AV-HuBERT at each depth (I9), ja-FT vs en-FT (queued) |
| Clip-level averaging over all windows | robust offset | same | (c) already uses the whole clip, so SyncNet's 0.2 s is a receptive-field limit, not an evidence-pooling limit | window sweep inside Synchformer (PREREG_WINDOW, queued) |

## 4. Why "is it the judge or the language?" has stalled
Three numbers already in hand say the answer is inside the score, not only in the clips. (a) Trained heads on frozen SyncNet features raise Japanese swap AUC to 0.970 but keep the lip-motion slope at 1.22 to 1.24 SD per log unit (F4): the slope lives in the features or the task, not the head. (b) Matching windows on visible visemes and lip motion leaves 85% of the gap (viseme pilot). (c) On the 577-clip run, Synchformer's p(0 s) is below 0.01 for 64% of English and 55% of Japanese clips and 78% of both predict +0.2 s, so "0.11 SD" measures the prior lean and a saturated probability more than evidence. The decomposition in section 2 of the prereg separates the possible carriers exactly, which none of the earlier tests could.

## 5. Ranked experiments (cheapest and most informative first)
1. Pilot, cloud CPU, now: SyncNet v2 on 175 TalkVid clips, I1, I2, I5 (`PILOT.md`). Done or running.
2. I2 + I3 + I5 at full scale, SyncNet and StableSyncNet (`30_internals.sbatch`, ~2 GPU-h). Decides energy vs static vs evidence.
3. I6 to I8 Synchformer (`31_synch_internals.sbatch`, ~2 GPU-h). Decides whether the small Synchformer gap is real or masked.
4. I4 gain transfer function for all nine judges (`33_gain.sbatch`, ~5 GPU-h). Decides whether front-end depth explains the window ranking.
5. I9 AV-HuBERT layer sweep (`32_avh_layers.sbatch`, ~3 GPU-h). Cheapest possible fix if a layer is robust; also the cleanest training-language test.
Each has its decision rule in the prereg. Fix work (Phase 3) starts from whichever factor I2 and I4 implicate.

## 6. Architecture candidates, by which result would justify them
- M-energy wins: a sync score that is a normalised cross-correlation of per-clip whitened streams (a CCA readout), trained end to end with the offset-classification loss so the encoder learns features whose agreement, not size, carries the decision. Novel part: a provable invariance (score unchanged when either stream's dynamics are rescaled), tested with I4.
- M-evidence wins and I5 shows projection mismatch: multilingual adaptation of the projection only (cheap); and a fairness-style constraint on the confidence distribution of in-sync clips across languages at fixed swap AUC.
- M-evidence wins and evidence is missing in the encoder: the visual front end is the problem; replace the single linear temporal kernel with a deep amplitude-normalised temporal encoder, trained on viseme-balanced multilingual data.

## 7. Limits
TalkVid Japanese has 73 speakers in the study set and 13 in the public Hugging Face pilot. Embedding interventions are causal for the scoring stage only. MotionFormer and AST are frozen inside Synchformer, so I8 cannot reach their internals; a MotionFormer layer probe needs a separate hook (not planned yet). No logits were saved before this arm, so I6 needs the new run.

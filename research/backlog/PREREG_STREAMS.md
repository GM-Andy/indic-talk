# Prereg: stream perturbations (audio-only and video-only, timing kept)

Status: written 26 Nov 2026 before any score from this arm exists. Script `hpc_next/24_streams.py`, analysis `hpc_next/24b_streams_analyse.py`.

## Question
Is the en minus ja confidence gap carried by the audio stream, the video stream, or both? Which properties of each stream matter (pitch, formants, intonation, spectral detail, visual resolution, frame rate)?

## Design
Every r100 clip of the 577-clip sample (`results_hpc/judge_sample.csv`, headline exclusions) is scored by SyncNet v2, StableSyncNet and Synchformer under 27 conditions. Each edit touches one stream and keeps timing (zero-phase filters, duration kept). Each clip is also scored with one same-language, other-speaker donor audio with the same edit (swap negative).

| Family | Conditions | Control |
|---|---|---|
| Pitch and formants together (phase vocoder) | a_pitch_dn4, a_pitch_up4 | a_pv_null |
| F0 only, formants only, monotone (WORLD) | a_f0_dn4, a_f0_up4, a_f0_flat, a_formant_dn (0.88), a_formant_up (1.12) | a_world_null |
| Envelope only (noise vocoder) | a_voc8, a_voc1 | a_null |
| Band limits, noise, level | a_lp3400, a_hp1000, a_snr10 (pink), a_gain_m12 | a_null |
| Visual detail | v_res112, v_res56, v_blur2, v_crf40 | v_null (re-encode) |
| Temporal resolution | v_fps12 (each frame shown twice) | v_null |
| Colour, geometry, stabilisation | v_gray, v_flip, v_dark, v_jitter4, v_rgb | v_null |

`v_rgb` also checks a pipeline issue: `08_judges` and `rep_judges` give StableSyncNet cv2 BGR frames, but LatentSync trains it on RGB.

## Primary statistic
dgap = gap(condition) minus gap(control), paired on the same clips. gap = (mean en minus mean ja) / SD en, both taken inside the condition. Synchformer uses p_corr, the class at the measured +0.2 s zero point. Raw p_true is secondary. 95% CI from a speaker bootstrap within language (2,000 draws, seed 0). Holm correction across the ja dgap family (22 edits x 3 judges).

## Predictions (each falsifiable)
- S1, audio carries part of the gap: at least one of a_voc8, a_voc1, a_f0_flat, a_formant_* changes the SyncNet ja gap by |dgap| >= 0.25 SD (Holm p < 0.05) while ja swap AUC stays >= 0.80. If every audio edit gives |dgap| < 0.15 SD with CIs inside +-0.25, the audio stream is ruled out as a carrier at this resolution.
- S2, pitch accent: a_f0_flat shrinks the ja gap more than the en gap (dgap < 0). Japanese is a pitch-accent language, so judges that read F0 movement as articulation evidence would be helped by removing it. A null here is informative too.
- S3, visual detail: v_res56 and v_blur2 widen the ja gap (dgap > 0) if the deficit comes from small mouth movements that need resolution. If dgap is about 0 while scores fall in both languages, resolution is not the language-specific factor.
- S4, frame rate: v_fps12 hurts the shorter-window judges more (SyncNet > StableSyncNet > Synchformer drop in mean score).
- S5, pipeline: v_rgb changes StableSyncNet scores. If ja and en move differently (|dgap| >= 0.15 SD), every StableSyncNet number so far carries a channel-order artefact and must be rescored.

## Controls and checks
a_null must reproduce `judges.csv` r100 scores (rank correlation > 0.99) or the run is invalid. Nulls (a_pv_null, a_world_null, v_null) must stay within 0.1 SD of a_null in mean score, otherwise the edits within that family are read only against their own null. Power: the paired noise floor from r100 vs r1null gives a minimum detectable dgap of about 0.13 to 0.15 SD at 73 ja speakers (`results/calpower/noise.csv`).

## Budget
About 6 s per clip x condition x pair [estimate], 604 clips x 27 conditions x 2 pairs, run as 6 shards of about 5 h, 7 GB GPU and 4 CPUs each. Total about 30 lane-hours on rtx slices or one H200 shared with other lanes.

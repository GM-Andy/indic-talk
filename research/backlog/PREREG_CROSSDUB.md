# Prereg: cross-dubbing with a lip-sync generator (2 x 2 face x audio language)

Status: written 26 Nov 2026 before any generation. Scripts `hpc_next/28_crossdub_*.py`, job `28_crossdub.sbatch`, setup `hpcq/login/crossdub_setup.sh`.

## Question
Real video cannot be re-dubbed in another language while staying in sync. A generator can: LatentSync 1.6 redraws the mouth of a face clip to follow any audio. Generate every face with both an English and a Japanese donor voice (never its own). Then judge scores split into an audio-language effect (within face, paired) and a face-language effect.

## Design
60 en and 60 ja face clips (one per speaker, seeded) x {en donor, ja donor} = 240 generated clips, 5.2 s, LatentSync defaults (stage2_512, 20 steps, guidance 1.5, DeepCache), seed per clip. Scored with rep_judges (true and swapped audio).

## Predictions
- X1: SyncNet audio_effect > 0 (CI excludes 0): Japanese audio lowers confidence on the same face. Since the generator makes the lips follow the audio, this says Japanese speech drives either less salient generated lip motion or less confident audio features. Both are language-of-speech causes, not face or recording causes.
- X2: face_effect is about 0 (CI within +-0.2 SD) once both cells are generated. A positive face effect would point to the face (identity, camera, region) rather than speech.
- X3: interaction is about 0.

## Confounds stated now
LatentSync is trained with StableSyncNet as its sync loss, so StableSyncNet numbers here are not independent; SyncNet and Synchformer are the primary judges. Generated lip motion comes from an English-heavy generator, so X1 cannot separate "Japanese speech has less visible articulation" from "the generator under-articulates Japanese". The stream-perturbation arm and the viseme test address that split.
Swap AUC per cell must be >= 0.8, otherwise generation failed to produce synced lips for that cell.

## Budget
Setup on the login node (new venv, about 6 GB). About 18 GB GPU [estimate], about 3 h on an H200 or a 48 GB slice.

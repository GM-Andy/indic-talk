# Synchformer zero point on its own LRS3 clip (26 Nov 2026, CPU, this repo's 16_synch_zero_point.py)

Question: is the +0.2 s zero-point error we saw on TalkVid caused by our preprocessing?

Answer from one clip: no. The official example.py input path, on the LRS3 clip that ships with the
Synchformer repo (its own training domain), already leans +0.2 s. At true offset 0 the model picks
+0.2 s at 3 of 5 crop starts (p(+0.2) = 0.74 to 0.90), and puts essentially no mass on -0.2 s at
any start. Our 08 audio path (separate PCM wav) gives the same numbers to two decimals, so the AAC
read is not the cause. The repo's `example.py` itself, run on this clip at crop start 0, gives
p(0) = 0.75 and p(+0.2) = 0.25, which this script reproduces.

Limits: one clip, one speaker. This shows the lean exists in the official pipeline; it does not
measure its size across clips. The window sweep reports the zero point per language from raw outputs.

Window check: shorter decision windows (same clip) keep the positive lean (mean predicted
+0.03 to +0.34 s at 0.64 s). `window_logits(S=14)` reproduces the official forward pass (see the
check line below).

# Synchformer zero point on the shipped LRS3 clip

Clip: `data/lrs3/h264_uncropped_25fps_256side_16000hz_aac/pretrain/C8zY0oAdQrs/00018.mp4` (393 frames). Device: cpu. True offset 0 in every row.
Lag between the two audio reads (samples, + means the AAC read is later): 0.

Check: max |official logits - window_logits(S=14)| = 0.00e+00.

| source | crop start (s) | window (s) | p(0) | p(+0.2) | p(-0.2) | predicted (s) |
|---|---|---|---|---|---|---|
| A official (mp4 AAC audio) | 0 | 4.80 | 0.75 | 0.25 | 0.00 | +0.00 |
| A official (mp4 AAC audio) | 0 | 2.56 | 0.65 | 0.35 | 0.00 | +0.10 |
| A official (mp4 AAC audio) | 0 | 1.60 | 0.35 | 0.65 | 0.00 | +0.13 |
| A official (mp4 AAC audio) | 0 | 0.96 | 0.54 | 0.44 | 0.00 | +0.09 |
| A official (mp4 AAC audio) | 0 | 0.64 | 0.45 | 0.19 | 0.00 | +0.26 |
| A official (mp4 AAC audio) | 1 | 4.80 | 0.10 | 0.90 | 0.00 | +0.20 |
| A official (mp4 AAC audio) | 1 | 2.56 | 0.15 | 0.85 | 0.00 | +0.20 |
| A official (mp4 AAC audio) | 1 | 1.60 | 0.18 | 0.82 | 0.00 | +0.20 |
| A official (mp4 AAC audio) | 1 | 0.96 | 0.64 | 0.31 | 0.00 | +0.06 |
| A official (mp4 AAC audio) | 1 | 0.64 | 0.25 | 0.29 | 0.01 | +0.23 |
| A official (mp4 AAC audio) | 2 | 4.80 | 0.15 | 0.85 | 0.00 | +0.20 |
| A official (mp4 AAC audio) | 2 | 2.56 | 0.38 | 0.62 | 0.00 | +0.10 |
| A official (mp4 AAC audio) | 2 | 1.60 | 0.22 | 0.78 | 0.00 | +0.13 |
| A official (mp4 AAC audio) | 2 | 0.96 | 0.22 | 0.56 | 0.00 | +0.11 |
| A official (mp4 AAC audio) | 2 | 0.64 | 0.26 | 0.24 | 0.01 | +0.34 |
| A official (mp4 AAC audio) | 3 | 4.80 | 0.66 | 0.34 | 0.00 | +0.00 |
| A official (mp4 AAC audio) | 3 | 2.56 | 0.33 | 0.67 | 0.00 | +0.20 |
| A official (mp4 AAC audio) | 3 | 1.60 | 0.29 | 0.71 | 0.00 | +0.20 |
| A official (mp4 AAC audio) | 3 | 0.96 | 0.51 | 0.42 | 0.00 | +0.11 |
| A official (mp4 AAC audio) | 3 | 0.64 | 0.29 | 0.30 | 0.00 | +0.03 |
| A official (mp4 AAC audio) | 4 | 4.80 | 0.26 | 0.74 | 0.00 | +0.20 |
| A official (mp4 AAC audio) | 4 | 2.56 | 0.38 | 0.62 | 0.00 | +0.10 |
| A official (mp4 AAC audio) | 4 | 1.60 | 0.26 | 0.74 | 0.00 | +0.13 |
| A official (mp4 AAC audio) | 4 | 0.96 | 0.55 | 0.43 | 0.00 | +0.09 |
| A official (mp4 AAC audio) | 4 | 0.64 | 0.41 | 0.26 | 0.02 | +0.23 |
| C ours (PCM wav) | 0 | 4.80 | 0.75 | 0.25 | 0.00 | +0.00 |
| C ours (PCM wav) | 0 | 2.56 | 0.65 | 0.35 | 0.00 | +0.10 |
| C ours (PCM wav) | 0 | 1.60 | 0.35 | 0.65 | 0.00 | +0.13 |
| C ours (PCM wav) | 0 | 0.96 | 0.54 | 0.44 | 0.00 | +0.09 |
| C ours (PCM wav) | 0 | 0.64 | 0.45 | 0.19 | 0.00 | +0.26 |
| C ours (PCM wav) | 1 | 4.80 | 0.10 | 0.90 | 0.00 | +0.20 |
| C ours (PCM wav) | 1 | 2.56 | 0.15 | 0.85 | 0.00 | +0.20 |
| C ours (PCM wav) | 1 | 1.60 | 0.18 | 0.82 | 0.00 | +0.20 |
| C ours (PCM wav) | 1 | 0.96 | 0.64 | 0.31 | 0.00 | +0.06 |
| C ours (PCM wav) | 1 | 0.64 | 0.25 | 0.29 | 0.01 | +0.23 |
| C ours (PCM wav) | 2 | 4.80 | 0.14 | 0.86 | 0.00 | +0.20 |
| C ours (PCM wav) | 2 | 2.56 | 0.38 | 0.62 | 0.00 | +0.10 |
| C ours (PCM wav) | 2 | 1.60 | 0.22 | 0.78 | 0.00 | +0.13 |
| C ours (PCM wav) | 2 | 0.96 | 0.22 | 0.56 | 0.00 | +0.11 |
| C ours (PCM wav) | 2 | 0.64 | 0.26 | 0.24 | 0.01 | +0.34 |
| C ours (PCM wav) | 3 | 4.80 | 0.65 | 0.35 | 0.00 | +0.00 |
| C ours (PCM wav) | 3 | 2.56 | 0.32 | 0.68 | 0.00 | +0.20 |
| C ours (PCM wav) | 3 | 1.60 | 0.29 | 0.71 | 0.00 | +0.20 |
| C ours (PCM wav) | 3 | 0.96 | 0.51 | 0.42 | 0.00 | +0.11 |
| C ours (PCM wav) | 3 | 0.64 | 0.29 | 0.30 | 0.00 | +0.03 |
| C ours (PCM wav) | 4 | 4.80 | 0.26 | 0.74 | 0.00 | +0.20 |
| C ours (PCM wav) | 4 | 2.56 | 0.38 | 0.62 | 0.00 | +0.10 |
| C ours (PCM wav) | 4 | 1.60 | 0.26 | 0.74 | 0.00 | +0.13 |
| C ours (PCM wav) | 4 | 0.96 | 0.55 | 0.43 | 0.00 | +0.09 |
| C ours (PCM wav) | 4 | 0.64 | 0.42 | 0.26 | 0.02 | +0.23 |

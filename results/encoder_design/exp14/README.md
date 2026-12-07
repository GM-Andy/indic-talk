# Plan experiments 1 and 4: identity-controlled language gap, encoder swap

Task ids exp14-*, HPC RES articsync_v3/results_encdesign/exp14_<set>. 3 seeds, clean video, scores averaged over
seeds per clip, threshold at 1% of English wrong-audio pairs of the same kind, 1,000 speaker-clustered bootstraps.
`ladder_<set>_v_null.csv`: FRR and gap G (non-English minus English FRR) per arm. `ladder_steps_*`: paired
differences (positive = the step lowers FRR or G).

Wrong-audio kinds (scripts/evaluate.py):
- `vb2_b1`, `zeroshot_6lang`: another speaker's clip (the original test).
- `vb2_b1_ss`: the same speaker's other clips (1,616 clips after pooling). `zeroshot_6lang_ss` is unusable:
  only 200 of 733 clips have a second clip from the same speaker, and none is English.
- `*_self`: the clip's own audio rotated by 1/3, 1/2 and 2/3 of its length (at least 1.2 s): same voice and
  recording, different words. Works for every clip in every language.

Arms: BiEncoder-1D = ArticSync (MMS speech, VTP + MultiVSR lips); SF-ML-Obj-WS = Synchformer's network with our
objective; SF-ML-WS = Synchformer's network and objective; SN-ML-WS = SyncNet's network. Encoder swap:
SpEN (English-only wav2vec 2.0 speech), VTPOnly (English-only lips), AllEN (both English-only), AllEN-HuBERT,
NoVTP (MultiVSR lips only).

# Split-B1 with same-speaker wrong audio (identity-shortcut control)

Wrong-audio negatives come from the same speaker's other clips in the same language, so the voice
always matches the face. Set `vb2_b1_ss` in scripts/evaluate.py, task `encss-vb2_b1_ss`.
1,682 of 1,816 Split-B1 clips kept (841 speakers, 202 English; clips whose speaker has no other clip are dropped).
Clean video, 3 seeds, threshold at 1% FAR on English negatives of the same kind.

| Head | Encoders | FRR, different-speaker negatives | FRR, same-speaker negatives |
|---|---|---|---|
| ArticSync (BiEncoder-1D) | MMS + MultiVSR | 11.3 | 18.4 |
| ArticSync-WS | MMS + MultiVSR | 11.3 | 16.7 |
| Synchformer head, our objective (SF-ML-Obj-WS) | MMS + MultiVSR | 16.6 | 24.1 |
| SyncNet head (SN-ML-WS) | MMS + MultiVSR | 23.9 | 23.9 |
| ArticSync head | Synchformer AudioSet | 3.6 | 21.2 |
| ArticSync head | Synchformer LRS3 | 7.4 | 33.1 |

Paired speaker bootstrap on the same-speaker set (ArticSync on MMS+MultiVSR minus the other row, FRR points):
vs SFEnc-LRS3 -16.0 [-20.8, 9.6]; vs SFEnc-AS -4.6 [-7.6, 12.8]; vs SF-ML-Obj-WS 0.0 [-6.7, 19.7].
The intervals are wide because only 202 English clips set the threshold.

Reading: on Synchformer's encoders our head's error rises 4.5 to 6 times once identity cues are removed,
so most of its 3.6 / 7.4 result came from voice-face identity, not sync. On our own encoders the rise is
smaller (11.3 to 18.4). The released Synchformer could not be scored here (its scores come from raw video
runs that were not repeated for these pairs).

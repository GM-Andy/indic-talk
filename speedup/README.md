# Speed-ups for training and scoring jobs (28 Nov 2026)

Goal: the same numbers, faster or in less GPU memory, so more lanes fit on the slices we hold.
Nothing here is switched on for running work. Running workers use frozen code snapshots.

## Where the GPU hours go

From the `_task_done.json` files collected in hpc-queue (247 tasks):

| Script | Tasks | GPU-hours | Kind |
|---|---|---|---|
| 20_more_judges (extra judges) | 36 | 48 | scoring |
| 24_streams (stream edits, dose and speed ladders) | 39 | 44 | scoring |
| 32_avh_layers (AV-HuBERT layer dumps, H200) | 2 | 24 | internals |
| 40_course_diag | 3 | 15 | internals |
| 29_e2e_syncnet + 41_course_fix (fine-tunes) | 30 | 22 | training |
| 54_design_core | 13 | 11 | scoring |
| 60_pj (JEPA-style judge, features + training) | 7 | 2 | training |

Training is a small share. A course fine-tune is 12 to 28 minutes, the PJ judge trains in 20.
Scoring is most of the bill, and scoring tasks book far more GPU memory than they use.

## What changed (all verified equal to the old code)

| Change | File | Check | Result (cloud CPU) |
|---|---|---|---|
| Synchformer visual features computed once per video, reused for every audio (shifts, swap donor, audio edits) | `fast_judges.SynchVisCache`, hook `FAST_JUDGES=1` in `24_streams.py`, `54_design_core.py` | `bench_synch.py`, real LRS3 checkpoint, 2 clips x (3 shifts + swap) | p_true identical (max diff 0.0), offsets 8/8 equal, 3.6x faster. Expected 1.8x for streams (2 audios per video), ~6x for design_core (8 audios) |
| Fine-tune loader: frame count and full-clip MFCC once per clip (cached npz), decode only the frames up to the sampled segment | `train_fix_fast.py --fast_data 1` | `test_train_fast.py` | batches bit-identical over 3 epochs; 139 to 53 ms per item (2.6x) on 6 to 9 s clips |
| Fine-tune lip tower run once over the L+4 frames, not on L stacked 5-frame windows | `train_fix_fast.py --sliding_lip 1` | `test_train_fast.py` | float64: identical to 1e-15 (run) and 5e-10 (clip_conv); fp32 rounding only. Saves the 5x input copy (~1 GB at bs 16, L 24) |
| SyncNet scorer: whole-clip lip pass, uint8 to GPU, batched audio | `fast_judges.syncnet_score` | `bench_syncnet.py`, official example clip | LSE-C diff 2e-6, offsets equal. Same FLOPs, so only 1.1x on CPU; the GPU gain (fewer small launches) is unmeasured |

Things I checked and dropped: the "5x fewer FLOPs" idea for SyncNet's lip tower is wrong (only the first conv
sees 5 frames, and it computes the same outputs either way). bf16 for SyncNet would change LSE-C at the 1e-3
level, so it is not "the same results" and is left out.

## Packing: book what tasks use

Measured peaks (task logs, `torch.cuda.max_memory_reserved` or `peak_gb`) against what tasks book:

| Task family | Books | Measured peak | Suggest | Lanes per 24 GB slice (GPU limit) |
|---|---|---|---|---|
| 24_streams / 54_design_core (3 core judges) | 8 to 10 GB | 3.3 GiB | 4 GB | 2 to 5 |
| 41_course_fix train (L 24, bs 16) | 12 GB | 6.4 GB | 8 GB (7 with sliding_lip) | 1 to 2 |
| 60_pj train / feats | 6 GB | not logged | measure with the benchmark job | |

The worker already caps lanes by CPUs too (worker cpus x 1.5), so on a 24 GB slice four 4-CPU scoring lanes
is the practical maximum. The 27 Nov OOM failures were the MIG memory bug (fixed), not under-booking.

## Switch-over plan

1. Run `hpc_next/70_speedup_bench.sbatch` once (one 24 GB lane, 4 GB, ~40 min [estimate]) on a slice we already hold.
   It compares old and fast code on real clips: SyncNet on 20 clips, Synchformer on 6 clips x 8 audios,
   24_streams end to end on 20 clips x 3 conditions, and 300 fine-tune steps. Pass rule: scores within
   1e-4 (Synchformer, SyncNet), offsets equal, fine-tune losses within fp32/bf16 noise (< 1e-2 over 300 steps).
2. If it passes: new scoring tasks set `FAST_JUDGES=1` and `gpu_gb: 4`; new fine-tunes call
   `speedup/train_fix_fast.py` (same arguments) with `gpu_gb: 8`. Finished results stay as they are;
   nothing is rescored.
3. Next targets, by GPU-hours: 20_more_judges (AV-HuBERT and other extra judges, same visual-cache idea)
   and 32_avh_layers (23 H200-hours for two tasks).

## Benchmark result (sp-bench-1, RTX PRO 6000 MIG 1g.24gb slice, 28 Nov 2026)

Raw output: `speedup/results/SUMMARY.txt`.

| Part | Old | Fast | Speed-up | Equality |
|---|---|---|---|---|
| Synchformer, 6 clips x (7 shifts + swap) | 2.52 s/clip | 0.88 s/clip | 2.9x | p_true identical (0.0), offsets 48/48 |
| SyncNet scorer, 20 clips x 3 shifts | 0.31 s/clip | 0.14 s/clip | 2.3x | LSE-C max diff 4.8e-4 (GPU fp32 conv order), offsets 60/60. Misses the 1e-4 bar set in advance |
| 24_streams end to end, 20 clips x 3 conditions | 115 s | 89 s | 1.3x | StableSyncNet and Synchformer identical, SyncNet within 1.9e-4 |
| Fine-tune, 300 steps, L 24 | 0.58 s/step, 6.3 GB | 0.39 s/step, 4.8 GB | 1.5x, 24% less memory | val loss 3.0506 vs 3.0517 (bf16 noise); 27 s one-off clip meta |

End to end, streams gain little per lane because decoding, ffmpeg re-encodes and audio edits run on the CPU.
Per-slice throughput comes mostly from packing: streams peak at 2.4 GB per process (nvidia-smi) and 3.1 to 3.3 GiB
reserved, so a 4 GB booking fits 4 lanes on a 24 GB slice where 8 GB fits 2.

## Adopted 28 Nov 2026 (owner's choice: everything except the fast SyncNet scorer)

For any NEW task:
- Scoring with the three core judges (24_streams, 54_design_core): set `"FAST_JUDGES": "1"` in env and `"gpu_gb": 4`.
  The code must include this branch's hook (merge `speedup/` and the two hook blocks). Do not set `FAST_SYNCNET`.
- Course SyncNet fine-tunes: call `speedup/train_fix_fast.py` (same arguments as course/train_fix.py) and book `"gpu_gb": 8`.
- Tasks already queued or finished are left as they are; nothing is rescored.

# VoxBlink2 split A, six extra judges (exploratory, written before scoring)

Status: exploratory. Same judges, code and validity gate as `hpc_next/PREREG_JUDGES.md`
(commit baf1327). Nothing is tuned on these clips. Split B is not touched.

Inputs. Split A fixed sample (`hpc_next/results_hpc/vb2_splitA_sample.csv`, 1,509 clips), shards 3, 4, 5
of 6 (753 clips, the half that the Colab run scored for the core judges). Crops, 25 fps, 16 kHz audio and
the swap partner follow `replication/rep_judges.py` (`colab/vb2_versions.py`).

Judges: wav2lip_expert, synchformer_as, avh_large_vsr, avh_base_en, avh_base_vox, avh_base_ja.
Versions: `r100` (true audio), `swap` (partner audio). Shift 0 for all clips.

Deviations from PREREG_JUDGES.md:
1. No `r1null` arm exists for VB2. The validity gate is run on `r100` instead: shifts -2, 0, +2 on the
   first 20 clips of each language. Same thresholds (within 1 frame in at least 60% of clips; Synchformer
   top class within one class in at least 50% of English clips). Failing judges are reported, not used.
2. The rate arms (r076, r132) are not used. Bias is tested as in V1 to V4 of PREREG_VOXBLINK2.md:
   English 10th percentile cutoff per judge, Japanese minus English, Korean and Chinese controls,
   swap AUC. Speaker-clustered bootstrap, 2,000 resamples, FRR re-estimated inside each resample.
3. Half of split A, one pass: any result here is a hypothesis for the confirmatory run, not a claim.

Prediction (as in PREREG_JUDGES J1): positive Japanese gap for gate-passing judges. A null or negative
gap for the Japanese-trained AV-HuBERT is reported as such.

# ArticSync: a lip-sync judge that does not punish non-English speech

A lip-sync judge looks at a talking face and its audio and says whether they belong together and are in time. Such judges filter training data for talking-head generators and score dubbing and lip-sync models, so a judge that wrongly rejects real clips in some languages quietly removes those languages from datasets and leaderboards.

This repo has three parts:

1. **Establish.** Common judges (SyncNet, AV-HuBERT, Synchformer) reject real non-English clips far more often than real English clips at the same threshold, and the gap grows when the mouth is harder to see.
2. **Diagnose.** The gap follows the language the judge learned from, and it is tied to lip evidence: covering the forehead changes nothing, covering the mouth makes it worse.
3. **Fix.** ArticSync puts frozen pretrained lip readers and a multilingual speech encoder under a small projection trained on three languages, and compares lips with audio at 31 time offsets by a dot product. We then add parts on top (a larger cost-volume head, a fine-tuned lip encoder) and test whether each one helps. Everything is evaluated once on held-out speakers and on six languages the model never saw.

The full write-up, with every number linked to its CSV, is in [REPORT.md](REPORT.md).

## Headline result

Held-out speakers (VoxBlink2 Split-B1, 5 languages) and 6 languages never trained on, evaluated once. Real clips wrongly rejected when every judge accepts 1% of English wrong-speaker pairs:

| Judge | Split-B1, clean | 6 unseen languages, clean | Split-B1, mouth 75% covered | 5-frame shifts accepted (Split-B1) |
| --- | --- | --- | --- | --- |
| SyncNet | 52.0% | 14.3% | 80.0% | 11.7% |
| AV-HuBERT (English) | 17.1% | 10.0% | 41.2% | 11.1% |
| Synchformer | 28.7% | 7.3% | 35.1% | 22.7% |
| **ArticSync** | **11.3%** | **1.6%** | 43.8% | 29.2% |

ArticSync is the arm `BiEncoder-1D` in the CSVs. Its numbers are means over 3 seeds.

![per-language rejections](figures/language_gap.png)

On clean video ArticSync rejects fewer real clips than every published judge, in every Split-B1 language (7.2% to 13.2%, against 22.4% to 35.4% for Synchformer; 17.9 points fewer than Synchformer, [13.0, 25.4]). Shuffling language labels across speakers produces per-language differences as large as ArticSync's (p = 0.32); SyncNet's are far beyond chance (p < 0.001). On degraded video it does not beat Synchformer, and it accepts more 200 ms shifts. A larger cost-volume head on the same encoders gives the same clean result (11.0%), so the frozen multilingual encoders carry the gain. Details and speaker-bootstrap intervals: [REPORT.md, section 6](REPORT.md#6-held-out-results).

## Repo map

```
articsync/          the model: features, dot-product and cost-volume heads, losses, scoring
scripts/
  extract_features.py   frozen MultiVSR (lips) and MMS-300M (speech) features per clip and condition
  train.py              trains every arm in ARMS (3 seeds each); the arm table is the config
  fit_cca.py            closed-form CCA baseline on the same frozen features
  eval_baselines.py     scores SyncNet, AV-HuBERT, Synchformer on the same pairs
  evaluate.py           metrics, matched thresholds, speaker bootstrap CIs (dev and held-out)
  check_overlap.py      train vs eval speaker audit
  generate_latentsync.py  builds the real vs lip-synced fake test set
  predict.py            score one video file
  make_figures.py       every figure in figures/ from the CSVs in results/
baselines/          wrappers for the published judges
diagnosis/          the establish and diagnose experiments (SyncNet fine-tunes, crossover)
slurm/              the job scripts we ran
data/               clip ID manifests and how to rebuild the data (data/README.md)
results/            every number we report, as CSV
figures/            generated figures
PREREGISTRATION.md  the evaluation plan, locked before the held-out run
```

## Reproduce

```
pip install -r requirements.txt
export WORK=/path/to/work            # layout in data/README.md
sbatch slurm/01_features.sbatch      # frozen lip and speech features
sbatch slurm/02_train.sbatch         # CCA, every arm x 3 seeds, dev metrics
sbatch slurm/03_baselines.sbatch     # SyncNet, AV-HuBERT, Synchformer on the same pairs
sbatch slurm/05_heldout.sbatch       # one held-out evaluation with bootstrap CIs
```

ArticSync takes about 4 minutes per seed to train on one RTX 6000 (3 seeds in 747 s). The held-out evaluation with 1,000 bootstrap resamples takes 1 to 3 hours on 32 CPU cores.

Score one video:

```
python scripts/predict.py --video clip.mp4 --ckpt BiEncoder-1D_s0.pt
```

### Regenerate figures from the included results

Run these commands from the repository root. The plotting script uses the checked-in CSVs in `results/` and runs locally without a GPU, model weights, or video downloads.

```
python -m pip install pandas matplotlib
python scripts/make_figures.py --results results/heldout --out figures
```

## How we measure

- A **wrong-speaker pair** is a face with another speaker's audio (20 donors per clip). A **shifted pair** is the right audio moved by 3 or 5 frames (120 or 200 ms).
- Each judge's threshold is set so that it accepts 1% of wrong-speaker pairs on English held-out clips. At that threshold we report the share of real clips it rejects, per language. Same false-accept rate for every judge, so differences are in false rejections only.
- Conditions: clean, 8 fps (each frame held 3 times), H.264 CRF 34 (never seen in training), 75% of the mouth covered (never seen in training), and a forehead patch as a control.
- Confidence intervals: 1,000 bootstrap resamples over speakers, paired across judges.

## What does not work

- At the 1% wrong-speaker threshold ArticSync accepts 29% of 5-frame shifts, more than Synchformer (23%). It separates speakers better than it separates small time shifts.
- Its clean-video advantage disappears on 8 fps, heavily compressed or mouth-covered video, where Synchformer is as good or slightly better. Training uses a pixel augmentation that sometimes covers part of the mouth and blurs or holds frames, so these are not fully unseen conditions; H.264 compression itself is never applied.
- A cost-volume head (2D convolution over time and offset, peak pooling, a wrong-speaker state) ties the dot-product head on held-out data. Removing those parts one at a time did not raise false rejections.
- Fine-tuning the lip encoder with LoRA lowers clean rejections on one dev set but loses shift sensitivity and doubles held-out rejections (20.4% on clean Split-B1).
- The lip reader's training language matters less than we expected. ArticSync with only the 13-language MultiVSR encoder (11.7%) or only the English-trained VTP front end it is built on (11.4%) rejects as few clean held-out clips as with both (11.3%). The multilingual lip reader matters when the mouth is mostly covered on unseen languages (10.8% vs 20.5%). We did not swap the speech encoder for an English one.

## Contributors
Anahad Singh, Tanmay Mohan, Rohan Gupta, Rakshaan Thareja, Divyannsh Pincha

# ArticSync: a lip-sync judge that does not punish non-English speech

A lip-sync judge looks at a talking face and its audio and says whether they belong together and are in time. Such judges filter training data for talking-head generators and score dubbing and lip-sync models, so a judge that wrongly rejects real clips in some languages quietly removes those languages from datasets and leaderboards.

This repo has three parts:

1. **Establish.** Common judges (SyncNet, AV-HuBERT, Synchformer) reject real non-English clips far more often than real English clips at the same threshold, and the gap grows when the mouth is harder to see.
2. **Diagnose.** The gap follows the language the judge learned from, and it is tied to lip evidence: covering the forehead changes nothing, covering the mouth makes it worse.
3. **Fix.** ArticSync scores audio against video over a grid of time offsets using frozen multilingual lip and speech encoders, with a separate "wrong speaker" state. We test which parts of the head matter, then evaluate once on held-out speakers and on six languages it never saw.

The full write-up, with every number linked to its CSV, is in [REPORT.md](REPORT.md).

## Headline result

Held-out speakers (VoxBlink2 Split-B1, 5 languages) and 6 languages never trained on, evaluated once. Real clips wrongly rejected when every judge accepts 1% of English wrong-speaker pairs:

| Judge | Split-B1, clean | 6 unseen languages, clean | Split-B1, mouth 75% covered | 5-frame shifts accepted (Split-B1) |
| --- | --- | --- | --- | --- |
| SyncNet | 52.0% | 14.3% | 80.0% | 11.7% |
| AV-HuBERT (English) | 17.1% | 10.0% | 41.2% | 11.1% |
| Synchformer | 28.7% | 7.3% | 35.1% | 22.7% |
| **ArticSync** | **11.0%** | **2.7%** | 41.5% | 33.7% |

![per-language rejections](figures/language_gap.png)

On clean video ArticSync rejects fewer real clips than every published judge, in every Split-B1 language, with speaker-bootstrap intervals that exclude zero (e.g. 19.5 points fewer than Synchformer on Split-B1, [13.2, 28.3]). On degraded video it is tied with Synchformer, and it accepts more 200 ms shifts. A plain dot-product head on the same frozen encoders does about as well, so the encoders, not the head, carry the gain. Details and intervals: [REPORT.md, section 6](REPORT.md#6-held-out-results).

## Repo map

```
articsync/          the model: features, cost volume head, losses, scoring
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
python scripts/make_figures.py --results results/heldout --out figures
```

The flagship takes about 4 minutes per seed to train on one RTX 6000 (3 seeds in 747 s). The held-out evaluation with 1,000 bootstrap resamples takes 1 to 3 hours on 32 CPU cores.

Score one video:

```
python scripts/predict.py --video clip.mp4 --ckpt ArticSync-ACV-Lite_s0.pt
```

## How we measure

- A **wrong-speaker pair** is a face with another speaker's audio (20 donors per clip). A **shifted pair** is the right audio moved by 3 or 5 frames (120 or 200 ms).
- Each judge's threshold is set so that it accepts 1% of wrong-speaker pairs on English held-out clips. At that threshold we report the share of real clips it rejects, per language. Same false-accept rate for every judge, so differences are in false rejections only.
- Conditions: clean, 8 fps (each frame held 3 times), H.264 CRF 34 (never seen in training), 75% of the mouth covered (never seen in training), and a forehead patch as a control.
- Confidence intervals: 1,000 bootstrap resamples over speakers, paired across judges.

## What does not work

- At the 1% wrong-speaker threshold ArticSync accepts a third of 5-frame shifts, more than Synchformer. It separates speakers better than it separates small time shifts.
- Its clean-video advantage disappears on 8 fps, heavily compressed or mouth-covered video, where it ties with Synchformer.
- The cost-volume head (2D convolution, peak pooling, wrong-speaker state) did not lower false rejections on held-out data; removing those parts helped slightly.
- Fine-tuning the lip encoder with LoRA lowers clean rejections but loses shift sensitivity, so it stays an ablation.

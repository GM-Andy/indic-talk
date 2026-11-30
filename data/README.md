# Data

We release clip IDs, speaker IDs and the wrong-speaker donor lists. We do not release video or audio.

## Manifests

| File | Role | Clips | Speakers | Languages |
| --- | --- | --- | --- | --- |
| `train_split_a.csv` | training | 6,378 | 1,277 | en 2,435, ja 3,087, hi 856 |
| `dev_talkvid.csv` | model selection | 577 | 419 | en, hi, ja, ko, zh |
| `dev_voxblink2.csv` | model selection | 574 | 300 | en, ja, ko, zh |
| `test_vb2_split_b1.csv` | held-out test | 1,816 | 965 | ja 528, hi 495, ko 358, en 223, zh 212 |
| `test_zeroshot_6lang.csv` | held-out test, languages never trained on | 733 | 612 | es 267, en 263, pt 71, ru 56, ar 39, fr 37 |
| `test_bilingual_b1.csv` | held-out test, same speaker in two languages | 501 | 131 | en plus one of hi, ja, ko, zh |
| `test_latentsync_b1.csv` | real vs LatentSync 1.6 fakes | 240 | 120 | en, hi, ja (40 real + 40 fake each) |

Columns:
- `uid`: clip ID. VoxBlink2 IDs keep the VoxBlink2 speaker ID (`id002401`). MultiTalk and the six-language set use the YouTube video ID.
- `calib = 1`: the English clips whose wrong-speaker scores set each judge's 1% threshold.
- `donors`: the 20 other clips whose audio is pasted onto this face to make wrong-speaker pairs. Donors are drawn from other speakers of the same language where possible.

## Sources

- MultiTalk (multilingual YouTube talking heads): training only.
- VoxBlink2 (YouTube, multilingual speaker set): training, dev, Split-B1, bilingual and LatentSync sets.
- TalkVid: dev only.
- Six-language set: public YouTube talking-head videos we cut ourselves; IDs in the manifest.

## Splits

Every VoxBlink2 speaker goes to one bucket by `sha1(speaker_id) % 4` (`articsync/data.py`): buckets 0 and 2 form Split-A (training and the VoxBlink2 dev set), bucket 1 is the held-out Split-B1, and bucket 3 is Split-B2, which no script has read. `assert_no_split_b2` stops any run that touches bucket 3.

No speaker ID in `train_split_a.csv` appears in any dev or test manifest, and the VoxBlink2 dev and Split-B1 speakers are disjoint. TalkVid and MultiTalk use different ID schemes, so `scripts/check_overlap.py` also lists, for each dev clip, the most similar training clip by joint face and voice embedding (`results/dev/overlap_audit.csv`) for manual inspection.

## Expected layout on disk

Scripts take `--work` (or the `WORK` environment variable). The released manifests drop our local `mp4_path` column; to rerun, download the clips, add that column back, and place the files as below.

```
$WORK/
  software/                        MultiVSR, MMS-300M, SyncNet, AV-HuBERT, Synchformer code and weights
  articsync_v3/manifests/          train_split_a.csv, test_*.csv (with mp4_path)
  factorsync/manifests/            eval_talkvid.csv, eval_vb2_dev.csv (the two dev_*.csv here, with mp4_path)
  articsync_v3/feats/              written by scripts/extract_features.py
  articsync_v3/checkpoints/        written by scripts/train.py
```

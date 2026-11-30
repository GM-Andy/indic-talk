# Diagnosis experiments (REPORT.md sections 2 and 3)

These scripts produced `results/diagnosis/`. They use SyncNet-sized models, not ArticSync.

| File | What it does |
| --- | --- |
| `build_manifests.py` | builds the TalkVid and VoxBlink2 dev manifests (needs our internal preprocessing CSVs; the outputs are `data/manifests/dev_*.csv`) |
| `train.py` | fine-tunes SyncNet on one language mix (`snft_en`, `snft_ja`, `snft_enja`), 5 seeds each with equal clip counts; also trains `fs_*`, an earlier SyncNet-based model we dropped |
| `eval_harness.py` | scores a judge on the dev sets under every condition, including the forehead control |
| `analyse.py` | per-language rejection rates at the matched threshold, the crossover contrast, speaker-bootstrap intervals; `--permute_labels` reruns everything with shuffled language labels |
| `model.py` | the SyncNet-based model behind the `fs_*` arms |

Arm names in the CSVs:

| Arm | Meaning |
| --- | --- |
| `stock_syncnet` | SyncNet v2 as released |
| `delta_cos` | SyncNet v2 features with per-clip normalisation and cosine scoring, no training |
| `snft_en`, `snft_ja`, `snft_enja` | SyncNet fine-tuned on English, Japanese, or both |
| `fs_en`, `fs_enja` | the dropped SyncNet-based model |
| `synchformer_as`, `synchformer_lrs3` | Synchformer pretrained on AudioSet or LRS3. The numbers in this folder come from an earlier scoring rule that we later replaced. Use `results/dev/leaderboard_dev.csv` (`*_p0`, probability of the zero-offset class) for Synchformer |

Contrast `c2_crossover_diag_adv` is the home-language advantage: half of [(Japanese test: English model minus Japanese model) minus (English test: English model minus Japanese model)].

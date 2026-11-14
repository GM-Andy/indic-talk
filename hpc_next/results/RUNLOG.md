# IndicSync Causal Study — Run Log

## Step 0: Pre-registration
- Committed `PREREG.md` at repo root and pushed to branch `causal-study` (`c756665`) before touching any data.

## Step 1: Compute Environment Check (Kaggle, switched from Plaksha HPC per user instruction 2026-11-13)
- Notebook: `anahadsingh3/notebook03a580fabe`
- GPUs: 2x NVIDIA Tesla T4 (15,360 MiB VRAM each), Driver `580.178.04`, CUDA `13.0`, system torch `2.11.0+cu130` (Python 3.13.16).
- CPU / RAM / Disk: 4x Intel Xeon @ 2.00 GHz, 31 GiB RAM; `/kaggle/working` 20 GiB free, `/` overlay 967 GiB free.
- Tools available: `uv`, `mamba`, `ffmpeg 6.1.1`, `git`, `curl`, `wget`, `unzip`.
- Network from Kaggle:
  - `huggingface.co`: HTTP 200
  - `a3s.fi` (Synchformer `23-12-23T18-33-57`): HTTP 200
  - `raw.githubusercontent.com` (MultiTalk annotations): HTTP 200
  - `youtube.com`: `yt-dlp --extractor-args youtube:player_client=android` blocked on Kaggle datacenter IP (`Sign in to confirm you're not a bot`).
- Workaround for YouTube block (0 GPU time): download 8 s segments locally on Windows (same `yt-dlp` `android` client recipe from `01_download.sh`; verified working on `ja_01282`, 375 KiB in 3 s) and mount via private Kaggle Dataset (`anahadsingh3/indicsync-clips`).
- Missing Viva 2 SyncNet port: not available on Kaggle (no `/scratch/$USER/indicsync`). Using official `joonson/syncnet_python` (`run_pipeline.py` + `run_syncnet.py` with S3FD weights), validated on 20 clips against `team_per_clip.csv` `LSE-C`.

## Step 2: Data Preparation & Kaggle Datasets
- Local TalkVid download (`yt-dlp` android client + 1 retry pass): **1,188 / 1,210 (98.2%)** clips downloaded (`en=433, hi=400, ja=124, ko=106, zh=125`; `498.3 MB`). 22 failed downloads logged in `hpc_next/results/download_failures.csv`.
- Kaggle Datasets uploaded & `ready`:
  - `anahadsingh3/indicsync-study-code` (`team_per_clip.csv`, `hpc_next/*`, `articulation/*`)
  - `anahadsingh3/indicsync-pilot-clips` (20 pilot clips, 4 per language)
  - `anahadsingh3/indicsync-talkvid-clips` (`clips.tar`, 477 MB, all 1,188 TalkVid `.mp4` files)
- MultiTalk (`postech-ami/MultiTalk`): metadata (`english.json`, `japanese.json`, `mandarin.json`; no `ko`) and licence inspected (`https://github.com/postech-ami/MultiTalk#agreement`, agreement: `"The MultiTalk dataset is provided for non-commercial research purposes only."`). Deferred pending main TalkVid 2 GPU-hour budget sizing.

## Step 3: Software Setup & API Verification (Kaggle `anahadsingh3/indicsync-causal-v1`)
- Pinned repo commits verified: `syncnet_python=907c0b5`, `LatentSync=a229c39`, `Synchformer=b66668a`, `Practical-RIFE=bbfd2ea`, `TalkNet-ASD=6d68214`.
- Environment fix: `uv` Python `3.10.22` venv with `torch>=2.7+cu126`, `mediapipe==0.10.14`, `protobuf==4.25.3`, `onnx==1.16.1`, `insightface==0.7.3`, `faster-whisper==1.0.3`, `uroman`, `av<13` (system Python `3.13` lacks `mediapipe` wheel; pinning `onnx==1.16.1` + `protobuf==4.25.3` avoids `insightface`/`mediapipe` conflict).
- Script bug #1 fixed (`Synchformer`): added `Synchformer/model/modules/feat_extractors/visual` to `sys.path` to resolve `No module named 'motionformer_src'`.
- 20-clip official `syncnet_python` validation (`v5`, `--min_face_size 40 --min_track 25`): **20/20 clips tracked** in `133.0 s` (`4` workers across `2x T4`), `MAD = 0.962`, `median |diff| = 0.297`, `corr = 0.6292` (17/20 within `0.006–1.28`; 3 multi-face clips `en_00495`, `hi_00004`, `hi_00013` differed `3.75–4.80` due to differing face tracks).
- Script bug #2 fixed (`07_interventions.py`): RIFE `4.25` threw `RuntimeError: Expected size 256 but got size 224` on `224x224` face crops; added replicate padding to multiple of `64` (`rife_infer`) and crop back to `[:h, :w]`.
- Script bug #3 fixed (`09_phonetic.sbatch`): `torchaudio.load()` fails without `torchcodec` under newer `torchaudio`; switched WAV loading to `scipy.io.wavfile.read` -> `torch.from_numpy`.
- Script bug #4 fixed (`09_phonetic.sbatch`): `uroman` output contained punctuation (e.g. `,`) and passed as string instead of cleaned word list into `MMS_FA` tokenizer (`KeyError: ','`); normalized via `[re.sub(r"[^a-z']", "", w.lower()) for w in romanize(text).split()]`.
- Kaggle dataset & `SyncNetInstance` optimization (`syncnet_kaggle_bridge.py`): handled Kaggle's automatic `.tar` extraction; implemented in-memory `SyncNetInstance` scoring (`cv2.VideoCapture` + `wavfile.read`, verified against official `s.evaluate()` on pilot clips).

## Step 4: Causal Study Fixes Before Final Run
- **Sign-convention fixes:** Updated `08_judges.sbatch` `Synchformer` target lookup (`GRID - shift/FPS` -> `GRID + shift/FPS`) and `analysis_items.py` offset accuracy (`pred_offset - audio_shift` -> `pred_offset + audio_shift`) to match `shift > 0` audio delay (`pred_offset` shifts by `-shift`).
- **Performance & VRAM fixes:**
  - `07_interventions.py`: batched RIFE optical-flow interpolation (`bs=32`, `@torch.inference_mode()`) and restricted `warp_mouth` inverse piecewise-affine remapping to each frame's lip-mask bounding box.
  - `08_judges.sbatch`: added `@torch.no_grad()` to `stable_prep`/`stable_score` (resolving 14.38 GiB autograd graph leak / CUDA OOM) and `torch.cuda.empty_cache()` guards; batched `common.py` `fan_landmarks` (`bs=16`, `torch.no_grad()`).
  - `09_phonetic.sbatch`: added `libcublas.so.12` CUDA probe with CPU `int8` fallback, passed float waveform arrays directly to `faster-whisper` (`av` compatibility), and fixed `MMS_FA` `TokenSpan` iteration (`sp.token`, `sp.start`, `sp.end` instead of list-indexing `labels[tokens[ti]]`).
  - `analysis_core.py`: fixed `boot_order()` (`H5`) to compute per-speaker-bootstrap `en.z.mean() - ja.z.mean()` gap per judge rather than pooling across all five languages.

## Step 5: Main Causal Run & Phonetic Recovery (Kaggle 2x T4)
- **Main run (`anahadsingh3/indicsync-causal-v11`, v6):**
  - Sample (`MAX_PER_LANG=10`, seed 0): **50 clips** (`10` each `en, hi, ja, ko, zh`), priority grid (`VERSIONS = r076, r100, r132, r1null, k070, k100, k140, k1null`, `SHIFTS = (0, -2, 2)`, 3 judges + MediaPipe & FAN lip tracking).
  - Wall timings: `preprocess = 193.2 s`, `asd = 46.8 s`, `interventions = 1447.9 s`, `judges = 7740.6 s`; total = `9511.2 s` (`158.5 min` wall, `317.0` T4 GPU-minutes across `2x T4`). Given slow T4 judge throughput (`~5.2` T4 GPU-min/clip), kept `MAX_PER_LANG=10` and omitted MultiTalk (per `PREREG.md` priority rules) rather than exceeding reasonable compute bounds.
- **Phonetic + analysis recovery (`anahadsingh3/indicsync-causal-phon`, v2):**
  - Re-ran fixed `09_phonetic.sbatch` (`WHISPER_MODEL=large-v3` + `uroman` + `MMS_FA`) on all **50 clips** in `101.9 s` (`50/50 align_ok=True`, `0` errors) and re-executed `05_analyse.py` on merged `v11 v6` judge/ASD/preprocess tables.
- **Data quality & exclusions:**
  - TalkNet-ASD ran on `45` unlabeled clips and excluded `2` `not_talking` clips (`zh_01210` active_share `0.00`, `ja_01417` `0.44`); `0` clips failed `preprocess` (`face_rate >= 0.6`).
  - Final analyzed sample: **48 clips, 48 speakers, 3,456 scored judge rows** (`3` Synchformer shift rows on 1 version just below 5.0 s `78720 < 80000` samples skipped cleanly).

## Step 6: Methodological Caveats Observed
- **Synchformer offset quantization:** `Synchformer` (`21` discrete bins over `+/-2.0 s`, `0.2 s = 5.0 frames` spacing) cannot satisfy `|pred + shift| <= 1 frame` at `shift = +-2` frames and shows an ~`+3` frame baseline offset relative to `SyncNet v2` / `StableSyncNet` on `25 fps` face crops, pushing most `en` `r1null` (`shift=0`) clips into the `+5 frame` bin (`p[0]` low) while `T2` confirms it ignores pixel-amplitude scaling (`coef = -0.102, p = 0.939`).
- **Dual lip-tracker agreement:** `lip_speed_mp` and `lip_speed_fan` correlate well in `hi` (`r=0.792`), `ko` (`r=0.549`), and `ja` (`r=0.353`) but diverge in `en` (`r=0.113`) and `zh` (`r=0.177`), driving divergent `T4` mediation signs between MediaPipe (`71.6%` mediated, `p=0.040`) and FAN (`ACME=+1.16`).


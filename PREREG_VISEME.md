# Pre-registration: viseme-matched window test (START_HERE Step 4, direction 1)

Date: 2026-11-26. Branch: `claude/project-thread-l7q9tg` (from `causal-study`). Status: written before any window-level data exists. Freeze on commit; changes go in a dated section 9 with the reason.

## 1. Question
SyncNet v2 rejects 66% of Japanese clips at the cutoff that rejects 10% of English, yet it finds the true offset equally often in both languages. Is the lower Japanese confidence explained by **what the mouth shows** (fewer bilabial closures, labiodentals and rounded vowels in Japanese speech), or does it remain when English and Japanese windows show the same mouth shapes?

## 2. Hypotheses
- **HV1 (content).** Matching SyncNet windows on phone-class content removes most of the English minus Japanese gap in per-window confidence: G1 / G0 < 0.3.
- **HV2 (not content).** The gap survives content matching: G1 / G0 >= 0.7 and the G1 CI excludes 0.
- **HV3 (motion, read only if HV2).** Also matching on measured lip motion in the same window (MediaPipe aperture range and speed) removes the rest: G2 CI includes 0 or G2 / G0 < 0.3. If so, Japanese speakers move their lips less for the same phones (a property of the video). If not, the residual is judge-side.

Between 0.3 and 0.7 is "partial": report G1 and G2 as estimated, with CIs. None of these outcomes says the judge is fair: the clips are in sync, so any confidence gap is a calibration problem. The test says what the calibration depends on.

## 3. Measurements
- **Unit:** one SyncNet v2 window (5 video frames, 0.2 s) on the unedited version `r100`, 25 fps face crop.
- **Outcome (primary):** per-window valley depth, `median_o d_i(o) - d_i(o*)`, where `d_i(o)` is the window's audio-visual distance at offset `o` (31 offsets) and `o*` is the clip's best offset. This is the per-window version of LSE-C. Secondary: `-d_i(o*)`. Both in SD of English windows.
- **Phone-class content of the matching audio span** (`hpc_next/viseme.py`). Transcript from faster-whisper large-v3. Phones from CMUdict (en) and pyopenjtalk (ja), written as Latin letters and timed with torchaudio MMS_FA. Classes: bilabial (p b m), labiodental (f v; Japanese f), rounded (en W UW UH OW AO OY; ja o w), compressed (ja u), open, spread, protruded (en SH ZH CH JH R ER; ja sh ch j), other, silence.
- **Why not reuse `results/phonetic.csv`:** `09_phonetic.sbatch` romanises Japanese with uroman, which reads kanji with Mandarin readings (checked: 東京 -> "dongjing", 日本語 -> "ribenyu"), and labels English by spelling. Its Japanese labial and rounding shares are not phone measures. Its rates also divide by summed letter-span time, not speech time (Japanese "morae rate" of 28 per s in the 48-clip file).
- **Lip motion:** MediaPipe inner-lip aperture per frame (`common.aperture_mp`), per window range, mean absolute frame change and mean.

## 4. Analysis (`hpc_next/19_viseme_match.py`)
- Windows with speech share >= 0.5. Exclusions: clips with > 20% of English words missing from CMUdict, clips with < 50 such windows, alignment failures (all reported with counts).
- **G0:** mean English minus mean Japanese.
- **G1 (primary):** coarsened exact matching. Strata: lip contact >= 40 ms (yes/no); rounded share 0, (0, 0.5], > 0.5; open share, same bins; speech share [0.5, 0.9) or >= 0.9; phone onsets <= 1, 2, 3, >= 4 (144 strata). Within-stratum English minus Japanese means, weighted by Japanese window counts.
- **G2:** G1 strata crossed with quintiles (pooled cutpoints) of aperture range and aperture speed.
- **CIs:** 2,000 bootstrap draws resampling speakers within language, seed 0.
- **Decision rule:** coded in `verdict()`; it is the rule in section 2, applied to G1 and G2.
- **Secondary:** OLS of depth on language plus continuous class shares (plus motion), speaker bootstrap.

## 5. Controls
- **Positive control (required):** in English, lip-contact windows score higher than other windows (CI above 0). If this fails, the labels do not track what the judge uses, and the test is **inconclusive**.
- **Measurement validity:** mean aperture is lower in lip-contact windows than in open-vowel windows, in each language. If not, the alignment is off for that language.
- **Negative control:** content labels rolled by half a clip within each clip. G1 on rolled labels should stay near G0.
- **Coverage:** if under 70% of Japanese windows find an English match, the result is inconclusive for G1 and we report the regression estimate instead.
- **Sensitivity:** Japanese u counted as rounded; Japanese f counted as rounded rather than labiodental.
- **Synthetic check (done 26 Nov, before real data):** with a planted pure content cause the estimator gives G1 / G0 = 0.31 and G2 ~ 0 (-0.05, CI -0.13 to +0.01); with a planted -0.8 SD language offset it gives G1 / G0 = 0.99 and G2 / G0 = 0.99. The negative control stays at G0 in both.

## 6. Data
English and Japanese clips of the HPC judge sample (`judge_sample.csv` from `results_hpc/`, the 577-clip run; about 150 ja clips [estimate]). If `results_hpc/` is not committed first, the job falls back to the 48-clip Kaggle sample and the result is exploratory only. Windows are not independent; all inference is at the speaker level.

## 7. Budget
One job on a `gpu:1g.24gb:1` slice, smoke on 3 clips per language first. Expected under 1 GPU-hour [estimate]; stop and reassess above 2. Analysis is CPU, minutes. Calendar: 1 day once the HPC is reachable.

## 8. What each outcome changes
- **HV1:** the Japanese penalty is mostly mouth-shape content. The paper reframes as "short-window judge confidence tracks visible articulation", and the fix is motion- or content-normalised confidence (START_HERE Step 5).
- **HV2 + HV3:** Japanese speakers show smaller lip movements for the same phones. Same framing as HV1, with the cause in speaker articulation, so the judge penalises a speaking style.
- **HV2, not HV3:** a language-linked residual remains after content and motion are matched. This is the strongest evidence of judge bias and makes the fine-tune test (Step 3) the priority.
- **Inconclusive:** fix the alignment (validity check) before anything else.

## 9. Changes after registration
- 2026-11-26, before any real data: gaps between aligned phones shorter than 0.25 s are split at their midpoint between the two neighbours. Before, gaps were filled only when shorter than 60 ms. Reason: the CPU smoke test showed MMS_FA spans are peaky (often 20 ms per letter), so short blanks were counted as silence. On the test clip, the mean silence share per window fell from 0.47 to 0.28.
- Smoke test (CPU, `syncnet_python` example clip, English): 309 windows, offset 3 and LSE-C 9.91. This matches the reference output of `syncnet_python` (offset 3, confidence about 10). The validity check passes: mean aperture is 0.046 in lip-contact windows against 0.215 in open-vowel windows. The positive-control direction holds: valley depth is 11.4 in lip-contact windows against 9.2 elsewhere. That is one clip, so it checks the code path only.
- **2026-11-26, data (before any real data was seen).** The 577-clip sample and the 1,188 TalkVid clips were not reachable (HPC copy missing, Kaggle dataset private). The first run used the public TalkVid-Bench language split (15 en, 12 ja clips, Hugging Face) plus the 8 en and ja clips of the shared Kaggle pilot set. Exploratory only, as section 6 says for any fallback sample.
- **2026-11-26, preprocessing.** No r100 versions existed, so `hpc_next/kaggle/bench_prep.py` writes r100 from the official syncnet_python track (25 fps, 224 crop) and the track's own audio. No retiming, so r100 here equals the unedited crop, as intended.
- **2026-11-26, bug fix in `19_viseme_match.py` (after seeing data).** `diff_ci` returned a NaN point and a made-up CI when one group was empty (no Japanese window had lip contact >= 0.5). It now returns NaN for both. Synthetic checks unchanged.
- **2026-11-26, note on the MMS_FA run.** `viseme_bench` and `viseme_pilot8` were computed before the 0.25 s gap-split rule above was merged, so they use the 60 ms rule. The MFA run does not use either rule.
- **2026-11-26, post hoc sensitivity (after seeing data, exploratory).** The positive control failed. MMS_FA letter spans average about 40 ms, so a gap of 60 to 300 ms between phones (often a stop closure) counts as silence. `hpc_next/kaggle/sens_regap.py` holds each phone until the next one starts for gaps under 0.15 s and 0.3 s. Not a pre-registered analysis.
- **2026-11-26, aligner (after seeing data).** Because of the failed positive control, phone times now come from Montreal Forced Aligner 3.4.5 (`english_us_arpa` with its dictionary for English; `japanese_mfa` with a per-corpus dictionary built from pyopenjtalk words for Japanese) via `hpc_next/20_mfa_phones.py` and `21_mfa_viseme.sh`. SyncNet windows, lip motion, classes, strata and the decision rule are unchanged. The positive control and both validity checks pass with MFA. The confirmatory run on the full en and ja set uses MFA, fixed before it starts.

# Sweep: metrics_eval (lip-sync metrics, talking-head and dubbing evaluation)

Note: the shared fetch budget ran out mid-sweep, so several candidates were found but not read (see "Not read"). Cards by this cluster: 11 new (some ids written by other clusters first and skipped).

| id | what | judge use | languages | depth |
|---|---|---|---|---|
| nayak2022_syncnet_full | SyncNet audit vs humans, German dubs (supersedes abstract card) | LSE as object of study | EN, DE | full |
| arxiv_2403.06421 | 2AFC human study of 13+ objective metrics, 4 generators | LSE-C/D vs human votes | 6 languages, no split | full |
| oskooei_computers2025 | Wav2Lip and GeneFace++ in Turkish, Persian, Arabic | LSE-D/C metric + MOS | TR, FA, AR | skim |
| arxiv_2005.03201 | Talking-head survey and benchmark, LRSD lipreading metric | none (LMD only cited) | not analysed | skim |
| arxiv_2512.09299 | VABench AV generation benchmark | DeSync, lip-sync confidence | not stated | skim |
| arxiv_2511.08613 | Identity leakage metrics via silent-input LSE | LSE as measurement | not stated | skim |
| arxiv_2603.03882 | UniSync dubbing model | LSE-C headline metric | not stated | skim |
| arxiv_2412.15322 | MMAudio, DeSync protocol origin | DeSync, ImageBind | n/a | abstract |
| arxiv_2404.07336 | PEAVS learned human-aligned sync metric | reference metric | not stated | abstract |
| arxiv_2011.03530 | Large-scale multilingual AV dubbing | unverified | multilingual | abstract |
Cards from other clusters already cover: arxiv_2608.25157, arxiv_2607.00726, arxiv_2610.16338, arxiv_2604.16808 (read by this cluster, cards written by others).

## What this cluster means for us
- Established: LSE-D/C vary across datasets (Nayak Table 1: LSE-C 7.84 LRS2 vs 6.29 Merkel German vs 3.60 Heroes) but nobody isolated language from speaker, channel or dataset.
- Nayak 2022 is the closest audit. It raised the language-independence question for German and never tested articulation, thresholds or normalisation. Cite it as prior and partial.
- Human-correlation evidence for LSE is thin: Zhang 2024 finds LSE-D 0.28 and LSE-C 0.23 2AFC agreement (below chance) on 10 identities and 4 generators, no language split.
- Oskooei 2025 is the only multilingual LSE-D/C evaluation found (TR, FA, AR). Language is confounded with recording condition, one identity, no stats. We should state our controlled design beats it.
- VABench and other AV benchmarks report lip-sync confidence as a quality number with six raters and no language or speaker stratification.
- Silent-input LSE (Yaman 2025 leakage) shows confidence can be high without audio-driven motion, consistent with our articulation-meter reading [inference].
- Judge accuracy is scenario dependent in non-speech benchmarks (AV-SyncBench, Sharma 2026 audit), a precedent for stratified judge evaluation.
- Applications to cite: filtering by Sync-C threshold, LSE-C as headline metric (UniSync), sync reward (SyncReward).
- No threat to novelty found in what was read.

## Not found
- Any paper reporting LSE-C/LSE-D by speaker group, gender, accent or articulation level.
- Any paper testing a fixed LSE-C filter threshold for bias against languages or low-articulation speakers.
- Any score normalisation (cohort or per-language) applied to SyncNet-style confidence.
- Any study of LSE-C on Indian languages.
- A paper showing generated video beating ground truth on LSE-C as a named metric-gaming result (the search returned only papers that report it in passing, not read).

## Not read (fetch budget exhausted, check next session)
- PVSync 2610.09223 (card exists from another cluster), AVBench 2605.24652, AVGen-Bench 2604.08540, MEMO 2412.04448, Video Editing for AV Dubbing 2505.23406, 2512.25066 mask-free dubbing, TBDub, VoxDub, UltraDub, SyncVoice 2512.05126, DisentTalk 2503.19001, surveys 2308.16041 and 2406.10553.

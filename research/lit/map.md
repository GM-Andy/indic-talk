# Literature map (26 Nov 2026)

22 cards in `cards/`; 7 read in full (SyncNet, Wav2Lip, Synchformer, LatentSync, VocaLiST, Yaman et al. AVS metrics, Perfect Match, Kim et al.). Queries in `queries.log`, novelty search in `novelty_search.md`.

## Threads

| Thread | Key papers | What is established | Gap for us |
|---|---|---|---|
| Sync judges | SyncNet (2016), Perfect Match (2019), Kim et al. (2021), VocaLiST (2022), Synchformer (2024), StableSyncNet in LatentSync (2024) | Longer temporal context gives higher offset accuracy on LRS2/LRS3 (SyncNet 75.8% at 0.2 s to 96.1% at 0.6 s; VocaLiST 92.8% to 99.8%). All trained and tested on English (BBC, LRS2/3, VoxCeleb2 is ~half English). | No per-language evaluation of any judge. SyncNet's "language independent" claim rests on a qualitative Korean/Japanese demo. |
| Sync metrics | Wav2Lip (LSE-C/D), Yaman et al. 2024 (AVSu/AVSm), THEval 2025 | LSE-C/D are the standard metric; they fluctuate with crop and translation and agree weakly with human preference. | Nobody separates "confidence" from "offset" errors, or asks what confidence depends on. |
| Data filtering | LatentSync (drop LSE-C < 3), DH-FaceVid-1K, Yang et al. 2020 | Sync-confidence filtering is a standard step and matters for training (LatentSync ablation). | Filter yield by language never reported. DH-FaceVid-1K says SyncNet "deviates" on non-English and retrains, with no numbers. |
| Multilingual talking heads | MultiTalk (Interspeech 2024), MuEx (2025), TalkVid (2025) | Lip sync quality of generators drops outside English; TalkVid's Table 4 shows generated-video Sync-C en > zh > pl. | These are generator results, confounded by generator quality. No audit of judges on real in-sync speech. |
| Visual speech across languages | Sekiyama (McGurk, Japanese), Ferguson (Japanese /u/ EMG), XLAVS-R, MuAViC, Ma et al. | Visual speech benefit varies by language; Japanese listeners rely less on lips; Japanese /u/ shows less lip-muscle activity than English [u] (n = 9, one vowel). | Weak, indirect evidence that Japanese articulation is less visible. Japanese labials are still clearly visible (labial vs non-labial 92%), so "few visemes" is not a given. |

## Established, believed, open
- **Established:** short windows are less reliable for offset; LSE-C is noisy and weakly tied to perception.
- **Believed (weak evidence):** English-trained SyncNet is biased on non-English (one unquantified sentence in DH-FaceVid-1K; Nayak et al. ICMI 2022 on German dubs, full text unread).
- **Open (our space):** whether the bias is in confidence or timing; whether it scales with window length within one architecture; what visual property drives confidence (motion rate, viseme content); how much a standard filter removes per language; a fix validated against swap negatives.

## Reproduction targets
1. Our own 66% / 19% headline (577-clip run, results not on this account): rerun from scratch.
2. Synchformer's +0.2 s zero-point shift on our inputs: check against the official `example.py`.
3. LatentSync's LSE-C >= 3 filter: confirm in their released data-processing code.

## To read manually
Nayak et al. ICMI 2022 and Oskooei MDPI 2025 (full texts blocked), THEval supplement (may have per-language Sync-C), "Can One Model Fit All?" (Wav2Lip on Turkish/Persian/Arabic).

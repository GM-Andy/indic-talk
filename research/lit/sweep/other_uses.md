# Sweep: other_uses (ASD, diarisation, dataset pipelines, separation, dubbing, broadcast, L2)

Fetch budget ran out after about 30 calls, so most cards are abstract depth. Not searched: VoxCeleb/LRS3/AVSpeech/VoxBlink/CN-CVS pipeline details, SPELL, WASD, Columbia, Ego4D AVD baseline paper, visual VAD, sign language, video-conferencing sync.

| id | what | judge use | languages | depth |
|---|---|---|---|---|
| arxiv_2609.06788 | L2 pronunciation, attention-lag stability index | own LSI, no SyncNet | L1 Mandarin, Hindi, Yoruba/Swahili, Spanish | full |
| arxiv_2505.21954 | UniTalk ASD benchmark, language subset | ASD models | English-heavy, some zh/ko/ja/vi/ar | skim |
| arxiv_2107.06592 | TalkNet | ASD model | not stated | abstract |
| arxiv_2303.04439 | Light-ASD | ASD model | not stated | abstract |
| arxiv_2301.08237 | LoCoNet | ASD model | not stated | abstract |
| arxiv_2309.12306 | TalkNCE | sync-style loss | not stated | abstract |
| arxiv_1901.01342 | AVA-ActiveSpeaker | benchmark | not stated | abstract |
| arxiv_2108.07640 | ASW, dubbed-video test | benchmark | not stated | abstract |
| arxiv_2111.14448 | AVA-AVD | diarisation | not stated | abstract |
| arxiv_2211.01299 | late AV fusion diarisation | lip-audio sync feature | not stated | abstract |
| arxiv_2410.22350 | quality-aware AV diarisation | visual quality weight | not stated | abstract |
| arxiv_2508.10580 | sync + face-voice ensemble, Ego4D | ASD, 70.2 mAP | not stated | abstract |
| arxiv_2402.13152 | AnnoTheia, Spanish ASD adaptation | ASD as face filter | Spanish | abstract |
| arxiv_2412.16530 | lip-sync loss in AV S2ST | LSE-D metric and loss | 4 pairs, unnamed | abstract |
| arxiv_2305.15403 | AV-TranSpeech | none | 2 pairs, unnamed | abstract |
| arxiv_1804.03619 | Looking to Listen / AVSpeech | none seen | not stated | abstract |
| arxiv_2101.03149 | VisualVoice | none | not stated | abstract |
| arxiv_2212.01686 | A/V desync acceptability, sports | human study | not stated | abstract |
| itu_bt1359 | broadcast timing tolerance | human thresholds | n/a | abstract (unread) |
| msdwild_is2022 | MSDWild | diarisation | unknown | listing only |

## What this cluster means for us
- ASD (TalkNet, Light-ASD, LoCoNet, TalkNCE) is the main other consumer of sync scores; UniTalk is the nearest multilingual ASD evaluation and reports pooled language subset only (no per-language, no calibration).
- UniTalk: AVA-trained TalkNCE 95.5 mAP on AVA but 77.5 on UniTalk. Domain shift dominates; language effect not isolated.
- 2609.06788 reports lower sync stability for non-native accents (0.83 vs 0.91) and L1 differences, but with its own measure, tiny data, no CIs. Weak support, not a threat.
- AnnoTheia adapted TalkNet-ASD to Spanish, a precedent that practitioners adapt per language.
- Lip-sync loss plus LSE-D metric in AV S2ST (2412.16530) spans four language pairs with no calibration discussion; good illustration of our concern.
- Sync-based ASD degrades on egocentric video (Ego4D 70.2 mAP with ensemble); judges are fragile to visual quality.
- Human tolerance work (BT.1359, sports study) shows thresholds depend on content; BT.1359 numbers need checking from the PDF.
- Must still verify: how VoxCeleb, LRS3, AVSpeech, VoxBlink, CN-CVS use SyncNet thresholds, since these pipelines may already have per-language effects.

## Not found
- Any ASD or diarisation paper reporting per-language calibration of sync scores: not found in the searches run.
- Any ASD fairness study by language or articulation: search returned only speaker-recognition fairness.
- Any L2 or accent study using SyncNet LSE-C/D: only 2609.06788 (own measure).
- Cohort score normalisation for sync judges: not found.

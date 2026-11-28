# Sweep: gen_filtering (sync judges in generator and dataset pipelines)

Budget note: the shared web-fetch budget ran out mid-sweep. Not read: EMO, VASA-1, MultiTalk paper details (card exists), Diff2Lip, VideoReTalking, DINet, IP-LAP, Seedance/Kling reports, HDTF, MEAD, CelebV-HQ, CelebV-Text, AVSpeech, VoxCeleb1/2, LRS2/LRS3, VoxBlink2, and a possible SyncNet-reward paper (arXiv 2508.11255, seen only as a search hit). Cards were read through a page-extraction tool, not by eye.

| id | what | judge use | languages | depth |
|---|---|---|---|---|
| arxiv_2512.14938 | TalkVerse, 2.3M clips, 6.3k h | SyncNet filter: abs offset <= 3 frames, conf > 1.6 | not stated in text | full |
| arxiv_2507.09862 | SpeakerVid-5M, 5.2M clips, 8.7k h | SyncNet for speaker-box match and offset metadata, no cut; Whisper and language-ID filters | not reported | full |
| arxiv_2412.00115 | OpenHumanVid, 13.2M clips filtered | SyncNet filter, no threshold; reference may be a different SyncNet [unverified] | 58 languages in content | skim |
| arxiv_2502.01061 | OmniHuman-1 | lip-sync + pose selector keeps 13 percent of 18.7k h; Sync-C metric | not stated | skim |
| arxiv_2409.02634 | Loopy | low lip-sync score videos excluded, 174 h kept | not stated | skim |
| arxiv_2505.20156 | HunyuanVideo-Avatar | LatentSync as async filter, 1,250 h | not stated | skim |
| arxiv_2508.18621 | Wan-S2V | Light-ASD active speaker filter, not SyncNet; Sync-C metric | not stated | skim |
| arxiv_2410.10122 | MuseTalk | SyncNet loss (weight 0.05); LSE-C metric | not stated | skim |
| arxiv_2411.16331 | Sonic | Sync-C/D metric only | not stated | skim |
| arxiv_2410.07718 | Hallo2 | metric only | not stated | skim |
| arxiv_2406.08801 | Hallo | metric only; cleaning removed about 23 to 34 percent | not stated | skim |
| arxiv_2407.08136 | EchoMimic | qualitative lip-audio filter, no score | not stated | skim |
| arxiv_2504.04842 | FantasyTalking | no sync threshold stated | not stated | skim |
| arxiv_2508.14033 | InfiniteTalk | metric only | not stated | skim |
| arxiv_2412.00733 | Hallo3 | not read | not stated | abstract |
| arxiv_2505.23525 | Hallo4 DPO | human-ranked reward, Sync-C metric only | not stated | skim |

## What this cluster means for us
- Established: SyncNet-family judges are used as hard data filters in at least TalkVerse (explicit), OpenHumanVid, Loopy, OmniHuman-1 and HunyuanVideo-Avatar (LatentSync). Only TalkVerse publishes a threshold (|offset| <= 3 frames, confidence > 1.6).
- Most papers report no threshold, no offset rule and no share removed. Our per-language audit would be the first public check of what such a filter does by language.
- TalkVerse's 1.6 cut is much looser than the LSE-C < 3 rule in our brief. We should test our claims at both cuts.
- OmniHuman-1 keeps only 13 percent of 18.7k h after lip-sync and pose criteria, so filter bias has a large cost in discarded data [number is the paper's; sync-only share unknown].
- SpeakerVid-5M adds language-sensitive filters (Whisper log-prob, language-ID agreement) that could remove unfamiliar-language speech by another route. [inference, needs a test]
- Threat check: none of the papers read analyses pass rates by speaker, articulation or language. No direct threat to novelty found yet.
- Verify before citing: OpenHumanVid's SyncNet reference [41] was reported as Raina and Arora 2203.14639, not Chung and Zisserman.
- Judge circularity: HunyuanVideo-Avatar filters with LatentSync and reports Sync-C; MuseTalk trains with SyncNet loss and reports LSE-C. Metric gains are partly judge-specific [inference].
- Reference scores: real HDTF video Sync-C 8.700 (Hallo paper). Sonic gets Sync-C 2.689 on CelebV-HQ, under 3.
- Application: ask TalkVerse and SpeakerVid-5M authors for stored per-clip confidence and offsets; SpeakerVid-5M stores offsets as metadata.

## Not found
- Any generator or dataset paper reporting sync-filter pass rates per language or per speaker.
- A confirmed paper using SyncNet confidence as a DPO or RL reward (one candidate, arXiv 2508.11255, unread).
- A Wan-S2V, OmniHuman or Loopy statement of the numeric sync threshold.
- Language breakdown of speech in OpenHumanVid (only "58 languages") or SpeakerVid-5M.

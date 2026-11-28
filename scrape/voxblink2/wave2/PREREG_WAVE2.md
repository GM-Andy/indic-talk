# Preregistration: VoxBlink2 wave 2, the confirmatory between-speaker set

Written 28 Nov 2026, before any wave 2 clip is downloaded or scored. Owner decision (28 Nov): the paper
confirms the clean-clip language gaps at full power, about 600 new speakers per language. Rules and power:
`research/audit/METHODOLOGY_AUDIT.md` (subsections 3 and 4). Code: this folder and
`hpcq/login/vb2_wave2_download.sh`.

## Role
Wave 2 is held out. No judge scores it until the freeze commit for the between-speaker claims (target early
January 2027). Until then only download status, language checks, clip quality metadata and the hand
inspection of a random gold subset may be looked at. It is disjoint from wave 1 (splits A and B).

## Sample
- Source: VoxBlink2 (CC BY-NC-SA 4.0, annotations only; clips are never committed).
- Speaker language from VoxBlink2's own Whisper labels: at least 90% of utterances in one language
  (Korean: 80%, because at 90% only 612 new Korean speakers exist), utterances in at least 2 videos,
  not in wave 1.
- New eligible speakers (counted 28 Nov from `asr_res`): en 41,435; zh 1,752; hi 1,584; ja 840; ko 612 at 90%,
  711 at 80%. Hindi is now in the design (VoxBlink2 has it; the earlier sample left it out), so the Hindi
  arm uses the same source and pipeline as the other languages.
- Order: per language, seed `voxblink2-<lang>-0`; usable and clip rules identical to wave 1
  (`vb2_sample.py`). Candidate caps: ja and ko all, hi 1,150, zh 820, en 820 usable speakers, so that about
  600 survive the exclusions [estimate: wave 1 kept 86 to 91% of speakers after download and language
  check; face and judge-pipeline losses add about 15%; Hindi loses about a third more to Whisper's hi/ur split].
- Expected yield [estimate]: ja about 600, ko about 500, hi about 600, zh and en about 600. Korean will fall
  short of 600; pooled with wave 1 split B (129 sampled Korean speakers) it reaches about 600. If it does not,
  the Korean minimum detectable effect is reported as achieved, not hidden.

## Exclusions (counted and reported per language)
1. Download failure (private, deleted, region blocked).
2. Language check: faster-whisper small on the clip's own audio. Keep if p(target) >= 0.8; for Hindi
   p(hi) + p(ur) >= 0.8, with p(hi) and p(ur) also reported.
3. Face box outside the frame (`oob`).
4. Judge-pipeline face track rule (as wave 1).
5. Hand inspection of a random 60 clips per language (audit subsection 7): the defect rates found set the
   exclusion rules for the whole wave before any score is seen. Inspection never removes single clips by eye.

## Download rules
Login node, CPU only, 2 workers, random 6 to 15 s sleep per request, stop after 5 consecutive
rate-limit errors and resume later. Cookies only from the environment. One language at a time in the order
ja, ko, hi, zh, en, so a stop leaves complete languages first.

## Analysis (fixed now, details in the audit)
Primary: false-reject difference (language minus English) at the frozen 1% English-swap cutoff, on
offset-invariant scores, mixed logistic model with speaker random effect; Holm over the 4 language
contrasts per judge; 20 swap donors per clip plus hard shifts as negatives. Secondary: low minus high
articulation tercile. Analysis code is run once on permuted language labels before unblinding.

## Known deviation from wave 1 (found in the smoke run, before any score)
The HPC login node uses yt-dlp's android client, which serves combined streams at 360p (640x360), so the
face box is cut from a 360p frame and scaled to 512x512 (box_scale 0.5). Wave 1 was fetched at up to 720p.
All wave 2 languages share this path, so between-language contrasts within wave 2 are unaffected, but wave 2
is not pooled with wave 1 without a resolution covariate, and source height is recorded per clip.

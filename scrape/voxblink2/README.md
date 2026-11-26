# VoxBlink2 speaker-scale sample (ja, ko, zh, en)

Prereg: `PREREG_VOXBLINK2.md`. Clips are never committed; only ids and derived tables.

1. Get VoxBlink2 annotations (CC BY-NC-SA 4.0) from the Drive folder linked at
   https://voxblink2.github.io: `spk_info.tar.gz`, `asr_res.tar.gz`, `vb2_meta.tar.gz`.
   gdown hits "quota exceeded" on `vb2_meta`; HTTP range requests on
   `https://drive.usercontent.google.com/download?id=<id>&export=download&confirm=t` work
   in 100 MB chunks until the quota trips, then resume later.
2. `python vb2_candidates.py asr_res data/candidates.csv`
3. `python vb2_sample.py order data/candidates.csv want.txt`, extract only those speakers'
   `meta/<spk>/` from the archive, then `python vb2_sample.py draw data/candidates.csv meta spk_info data/wave1_sample.csv`
4. `YTDLP_COOKIES=cookies.txt python vb2_download.py data/wave1_sample.csv CLIPS 6 ja`
   (yt-dlp needs `--js-runtimes node --remote-components ejs:github` in Nov 2026; the script adds them).
5. `python vb2_lid.py data/wave1_sample.csv CLIPS data/lid.csv`

Columns of the sample: uid, lang, spk (VoxBlink2 speaker id), split (A exploratory, B
confirmatory), spk_rank, clip_k, youtube_id, utt, start, end (s), utt_dur, kbps, x0..y1 (face
box union in VoxBlink2 pixels), face_w_med, upload date, theme.

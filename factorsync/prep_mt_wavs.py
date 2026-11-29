"""Pre-extract 16 kHz mono WAV files for any train_mt.csv rows that lack a separate .wav."""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorsync.common import SR, ffmpeg_bin, work_dir


def _extract_one(args):
    uid, vpath, wav_dir, ff = args
    out_wav = os.path.join(wav_dir, f"{uid}.wav")
    if os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
        return out_wav
    tmp_wav = out_wav + ".tmp.wav"
    cmd = [ff, "-y", "-v", "error", "-i", vpath, "-vn", "-ac", "1", "-ar", str(SR), "-acodec", "pcm_s16le", tmp_wav]
    r = subprocess.run(cmd)
    if r.returncode != 0 or not os.path.exists(tmp_wav) or os.path.getsize(tmp_wav) < 1000:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)
        return ""
    os.replace(tmp_wav, out_wav)
    return out_wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--wav_dir", default=str(work_dir() / "factorsync/mt_wav"))
    ap.add_argument("--out_manifest", default="")
    a = ap.parse_args()
    os.makedirs(a.wav_dir, exist_ok=True)
    df = pd.read_csv(a.manifest, dtype=str).fillna("")
    ff = ffmpeg_bin()

    jobs = []
    for r in df.itertuples():
        if r.wav_path and os.path.exists(r.wav_path):
            jobs.append(None)
        else:
            jobs.append((r.uid, r.video_path, a.wav_dir, ff))

    todo = [j for j in jobs if j is not None]
    print(f"Total rows={len(df)}, need wav extraction={len(todo)}", flush=True)
    res_map = {}
    if todo:
        with ThreadPoolExecutor(max_workers=16) as ex:
            outs = list(ex.map(_extract_one, todo))
        for j, o in zip(todo, outs):
            res_map[j[0]] = o

    new_wavs = []
    for r in df.itertuples():
        if r.wav_path and os.path.exists(r.wav_path):
            new_wavs.append(r.wav_path)
        else:
            new_wavs.append(res_map.get(r.uid, ""))
    df["wav_path"] = new_wavs
    valid = df[df["wav_path"].str.len() > 0].reset_index(drop=True)
    out_p = a.out_manifest or a.manifest
    valid.to_csv(out_p, index=False)
    print(f"Done: {len(valid)}/{len(df)} valid rows -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

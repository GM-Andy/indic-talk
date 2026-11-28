"""Step 4: independent language check on each downloaded clip (PREREG_VOXBLINK2.md s4; wave 2: PREREG_WAVE2.md).
Wave 2 adds p_hiur = p(hi) + p(ur), since Whisper splits spoken Hindi between the two labels.

Usage: python vb2_lid.py SAMPLE_CSV CLIP_DIR OUT_CSV
faster-whisper "small" (CPU int8) language ID on the clip's 5.2 s audio. Writes uid, lid, p_lid,
p_target. A clip is kept if p_target >= 0.5. Resumable.
"""
import csv, os, subprocess, sys
import numpy as np
from faster_whisper import WhisperModel

sample, clips, out = sys.argv[1:4]
target = {r["uid"]: r["lang"] for r in csv.DictReader(open(sample))}
done = set()
if os.path.exists(out):
    done = {r["uid"] for r in csv.DictReader(open(out))}
m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2)
new = not done
with open(out, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["uid", "lid", "p_lid", "p_target", "p_hiur"])
    for fn in sorted(os.listdir(clips)):
        uid = fn[:-4]
        if not fn.endswith(".mp4") or uid in done or uid not in target:
            continue
        a = np.frombuffer(subprocess.run(["ffmpeg", "-loglevel", "error", "-i", os.path.join(clips, fn), "-f", "s16le",
                                          "-ac", "1", "-ar", "16000", "-"], capture_output=True).stdout,
                          np.int16).astype(np.float32) / 32768
        if hasattr(m, "detect_language"):                  # faster-whisper >= 1.1
            lang, p, allp = m.detect_language(a)
        else:                                              # 1.0.x: detection runs inside transcribe(), before any segment
            _, info = m.transcribe(a, language=None, beam_size=1, without_timestamps=True)
            lang, p, allp = info.language, info.language_probability, info.all_language_probs
        d = dict(allp)
        pt = d.get(target[uid], 0.0)
        w.writerow([uid, lang, round(p, 3), round(pt, 3), round(d.get("hi", 0.0) + d.get("ur", 0.0), 3)]); f.flush()

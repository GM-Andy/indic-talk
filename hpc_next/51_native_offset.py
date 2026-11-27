"""DESIGN reference measure: a judge-free estimate of each clip's native audio-video offset.

Idea: at a bilabial closure (/p b m/) the lips must be shut. MFA phone intervals give when the sound
of the closure happens; MediaPipe lip landmarks give when the lips are visibly shut. Average the lip
aperture around all bilabial events of a clip and find where the average is smallest: that is the
visible closure time relative to the acoustic one. No SyncNet, Synchformer or any judge is used.
  offset (frames) > 0  <=>  lips close AFTER the sound (audio early); < 0 <=> audio late.
Calibration: physical lag between sound and visible closure is assumed within +-1 frame and equal for all languages.
Both are checked by the validation below and by the human frame-step sheet (52_label_sheet.py).

Inputs : TEXTGRIDS/<uid>.TextGrid (MFA output, phones tier), VERSIONS/<uid>/r100.mp4 (design clip, 25 fps)
Modes  : python 51_native_offset.py run   MANIFEST VERSIONS TEXTGRIDS OUT.csv [--inject 0,3,-3,6,-6]
         python 51_native_offset.py selftest      (synthetic check of the estimator, no data needed)
Output : uid, inject, n_events, offset, se, n_used. --inject shifts the phone times by k frames
         (same as delaying the audio by k frames) so recovery can be scored: expected offset = native - k.
"""
import re, sys
from pathlib import Path
import numpy as np

FPS = 25.0
BILAB = {"p", "b", "m", "pʲ", "bʲ", "mʲ", "pʰ"}


def norm_phone(s):
    return re.sub(r"[0-9ːˑ]", "", s.strip().lower())


def read_phones(tg):
    """Phone intervals (start, end, label) from a Praat TextGrid, tier named phones (else the 2nd interval tier)."""
    txt = Path(tg).read_text(encoding="utf-8", errors="ignore")
    tiers = re.split(r'item \[\d+\]:', txt)[1:]
    pick = None
    for t in tiers:
        m = re.search(r'name = "([^"]*)"', t)
        if m and m.group(1).lower().startswith("phone"):
            pick = t
    pick = pick or (tiers[1] if len(tiers) > 1 else tiers[0])
    out = re.findall(r'xmin = ([\d.eE+-]+)\s*xmax = ([\d.eE+-]+)\s*text = "([^"]*)"', pick)
    return [(float(a), float(b), norm_phone(c)) for a, b, c in out if c.strip()]


def bilabial_times(phones, min_dur=0.03):
    """Acoustic closure centres (s). Stops: the closure is the phone interval, centre is the middle."""
    return [(a + b) / 2 for a, b, p in phones if p in BILAB and b - a >= min_dur]


def aperture(lm):
    """Normalised inner-lip opening per frame from MediaPipe FaceMesh points (13 upper, 14 lower, 61/291 corners)."""
    out = np.full(len(lm), np.nan)
    for i, p in enumerate(lm):
        if p is None:
            continue
        w = np.hypot(*(p[291] - p[61])) + 1e-6
        out[i] = abs(p[14][1] - p[13][1]) / w
    return out


def estimate(ap, ev_s, half=6, min_events=4):
    """Offset in frames from an aperture series and acoustic event times; returns (offset, se, n_used)."""
    ap = np.asarray(ap, float)
    t = np.arange(len(ap)) / FPS
    ok = np.isfinite(ap)
    if ok.sum() < len(ap) * 0.8:
        return np.nan, np.nan, 0
    ap = np.interp(t, t[ok], ap[ok]); ap = (ap - np.median(ap)) / (ap.std() + 1e-9)
    taus = np.arange(-half, half + 1)
    rows = []
    for e in ev_s:
        f = e * FPS
        if f - half - 1 < 0 or f + half + 1 > len(ap) - 1:
            continue
        rows.append(np.interp(f + taus, np.arange(len(ap)), ap))
    if len(rows) < min_events:
        return np.nan, np.nan, len(rows)
    rows = np.array(rows)

    def argmin_sub(curve):
        k = int(np.argmin(curve))
        if 0 < k < len(curve) - 1:
            a, b, c = curve[k - 1], curve[k], curve[k + 1]
            den = a - 2 * b + c
            return taus[k] + (0.5 * (a - c) / den if den > 1e-9 else 0.0)
        return float(taus[k])

    est = argmin_sub(rows.mean(0))
    rng = np.random.default_rng(0)
    bs = [argmin_sub(rows[rng.integers(0, len(rows), len(rows))].mean(0)) for _ in range(200)]
    return est, float(np.std(bs)), len(rows)


def selftest():
    rng = np.random.default_rng(0)
    errs = []
    for true in (-6, -3, 0, 3, 6):
        for rep in range(30):
            n = 125; ev = np.sort(rng.uniform(0.3, 4.6, 8)); ap = 1.0 + 0.1 * rng.normal(size=n)
            for e in ev:                                        # lips close for ~3 frames at e*FPS + true
                c = e * FPS + true
                ap -= 0.9 * np.exp(-0.5 * ((np.arange(n) - c) / 1.5) ** 2)
            est, se, k = estimate(ap, ev)
            errs.append(est - true)
    errs = np.array(errs)
    print(f"selftest: median error {np.median(errs):+.2f} frames, 90% |error| {np.percentile(np.abs(errs), 90):.2f}")
    assert abs(np.median(errs)) < 0.3 and np.percentile(np.abs(errs), 90) < 1.0


def run(manifest, versions, tgs, out, inject):
    import cv2, pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common
    m = pd.read_csv(manifest, dtype=str); rows = []
    for r in m.itertuples():
        tg, mp4 = Path(tgs) / f"{r.uid}.TextGrid", Path(versions) / r.uid / "r100.mp4"
        if not (tg.exists() and mp4.exists()):
            continue
        cap, fr = cv2.VideoCapture(str(mp4)), []
        while True:
            ok, f = cap.read()
            if not ok: break
            fr.append(f)
        ap = aperture(common.mp_landmarks(fr)); ev = bilabial_times(read_phones(tg))
        for k in inject:
            est, se, n = estimate(ap, [e + k / FPS for e in ev])      # audio delayed by k frames: events move later
            rows.append(dict(uid=r.uid, dataset=r.dataset, lang=r.lang, inject=k, n_events=len(ev), offset=est, se=se, n_used=n))
    pd.DataFrame(rows).to_csv(out, index=False); print(len(rows), "rows ->", out)


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    else:
        inj = [0]
        if "--inject" in sys.argv:
            inj = [int(x) for x in sys.argv[sys.argv.index("--inject") + 1].split(",")]
        run(*sys.argv[2:6], inj)

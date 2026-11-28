"""In-sync gold set: build the blind labelling bundle (protocol: research/gold/PROTOCOL.md).

A human cannot see an 80 ms offset in real time, but can measure it: at a lip opening after a closure
(p, b, m, or any closed-mouth onset) the lips part within a few ms of the acoustic release. For each clip
this script finds up to 3 lip openings from MediaPipe lip aperture (no judge score is used anywhere),
and writes, per opening, a strip of 19 consecutive mouth frames (40 ms each) and a spectrogram of
exactly the same 760 ms, so the annotator clicks the first open frame and the burst, and the offset is
computed. Clips with no visible opening fall back to a two-alternative choice (clip vs a copy shifted
by +-80 ms, both slowed to 0.5x). Hidden catch items (a clip copied with a known audio shift) measure
the annotator's own accuracy.

Usage:
  python 56_gold_bundle.py MANIFEST OUT_DIR [--n-per-lang 100] [--langs en,ja,ko,zh] [--catch-frac 0.1]
                           [--nj 8] [--smoke N]
  python 56_gold_bundle.py selftest
Env: VERSION_DIRS = colon-separated dirs searched in order for <uid>/r100.{mp4,wav} (25 fps, 16 kHz).
Writes OUT_DIR/bundle/ (manifest.json, labeller.html if found, clips/<blind>/...), OUT_DIR/gold_key.csv
(blind id -> uid, language, dataset, catch shift; keep away from the annotator), OUT_DIR/summary.md and
OUT_DIR/gold_bundle_v1.tar. Media never leave scratch except through the owner's own scp.

Sign convention (same as 51_native_offset.py): offset_ms = t(lips open) - t(burst);
positive = the visible event comes after the sound (audio early). A catch item whose audio is delayed by
d ms should measure offset(original) - d.
"""
import hashlib, json, os, shutil, subprocess, sys, tarfile, tempfile
from pathlib import Path
import numpy as np

FPS, SR = 25.0, 16000
NSTRIP, TW, TH = 19, 128, 96            # frames per strip, tile size (4:3 mouth crop)
SPEC_H, WAVE_H = 150, 40
AFC_SHIFT_MS = 80
CATCH_SHIFTS_MS = [-120, -80, -60, 60, 80, 120]
DATASETS = ("talkvid", "multitalk", "voxblink2")
VERSION_TAG = "gold_v1"


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:12], 16)


# ---------------------------------------------------------------- sampling (no scores, hash order only)
def sample(man, langs, n_per_lang, catch_frac):
    import pandas as pd
    m = man[(man.split == "dev") & man.lang.isin(langs) & man.dataset.isin(DATASETS)].copy()
    assert (m.split == "dev").all(), "only dev clips may enter the gold set"
    m["_k"] = [h("gold1:" + u) for u in m.uid]
    m = m.sort_values("_k").groupby(["lang", "speaker_id"]).head(1)          # one clip per speaker
    pick = []
    for lg in langs:
        g = m[m.lang == lg]
        if g.empty:
            continue
        per = max(1, n_per_lang // g.dataset.nunique())
        got = g.groupby("dataset").head(per)
        pick.append(pd.concat([got, g[~g.uid.isin(got.uid)]]).head(n_per_lang))
    s = pd.concat(pick).reset_index(drop=True)
    rng = np.random.default_rng(h("gold1:order") % 2**32)
    # block order: each block holds one clip per language in random order, so any prefix is balanced
    queues = {lg: list(s[s.lang == lg].sort_values("_k").uid) for lg in langs}
    order = []
    while any(queues.values()):
        blk = [queues[lg].pop(0) for lg in langs if queues[lg]]
        rng.shuffle(blk); order += blk
    items = [dict(uid=u, shift_ms=0, catch_of="") for u in order]
    # catch copies: known audio shift, placed at least 40 items away from the original
    n_catch = int(round(catch_frac * len(order)))
    cands = sorted(order, key=lambda u: h("gold1:catch:" + u))[:n_catch]
    for i, u in enumerate(cands):
        it = dict(uid=u, shift_ms=CATCH_SHIFTS_MS[i % len(CATCH_SHIFTS_MS)], catch_of=u)
        j0 = next(k for k, x in enumerate(items) if x["uid"] == u and not x["catch_of"])
        far = [k for k in range(len(items) + 1) if abs(k - j0) >= 40] or [len(items)]
        items.insert(int(rng.choice(far)), it)
    afc_always = set(sorted(order, key=lambda u: h("gold1:afc:" + u))[:max(1, len(order) // 10)])
    for k, it in enumerate(items):
        it["blind"] = f"G{k + 1:04d}"
        it["afc_always"] = it["uid"] in afc_always and not it["catch_of"]
    return s, items


# ---------------------------------------------------------------- signal helpers
def shift_audio(a, ms):
    """Delay (ms > 0) or advance (ms < 0) the audio, keeping the length."""
    k = int(round(abs(ms) * SR / 1000))
    if k == 0:
        return a.copy()
    if ms > 0:
        return np.concatenate([np.zeros(k, a.dtype), a[:-k]])
    return np.concatenate([a[k:], np.zeros(k, a.dtype)])


def aperture_and_mouth(lm):
    """Inner-lip opening / mouth width per frame, and per-frame mouth centre and width (NaN if no face)."""
    n = len(lm)
    ap, cx, cy, w = (np.full(n, np.nan) for _ in range(4))
    for i, p in enumerate(lm):
        if p is None:
            continue
        ww = np.hypot(*(p[291] - p[61])) + 1e-6
        ap[i] = abs(p[14][1] - p[13][1]) / ww
        cx[i], cy[i], w[i] = (p[61][0] + p[291][0]) / 2, (p[0][1] + p[17][1]) / 2, ww
    return ap, cx, cy, w


def lip_events(ap, k=3, sep=10, edge=2):
    """Release frames: first frame above threshold after a closed run. Ranked by closure depth."""
    ok = np.isfinite(ap)
    if ok.sum() < 0.8 * len(ap):
        return []
    t = np.arange(len(ap)); a = np.interp(t, t[ok], ap[ok])
    q10, q90 = np.percentile(a, [3, 90])         # closures are brief: low anchor at the 3rd percentile
    if q90 - q10 < 0.03:                       # mouth barely moves
        return []
    th = q10 + 0.3 * (q90 - q10)
    ev, i = [], 0
    while i < len(a):
        if a[i] <= th:
            j = i
            while j < len(a) and a[j] <= th:
                j += 1
            if j < len(a) and i > 0 and edge <= j <= len(a) - 1 - edge:
                ev.append((q90 - a[i:j].min(), j))
            i = j
        else:
            i += 1
    out = []
    for depth, r in sorted(ev, reverse=True):
        if all(abs(r - o) >= sep for o in out):
            out.append(r)
        if len(out) == k:
            break
    return sorted(out)


def audio_events(a, k=3, sep=10, edge=2):
    """Fallback when no face landmarks: energy onsets after a quiet stretch (frame index of the onset)."""
    hop = SR // 100
    e = np.array([10 * np.log10(np.mean(a[i:i + hop] ** 2) + 1e-10) for i in range(0, len(a) - hop, hop)])
    if len(e) < 10:
        return []
    floor = np.percentile(e, 20)
    cand = []
    for i in range(4, len(e) - 3):
        quiet = e[i - 4:i].max() < floor + 6
        rise = e[i:i + 3].max() - e[i - 1]
        if quiet and rise > 12:
            cand.append((rise, int(round(i * 0.01 * FPS))))
    out = []
    for _, f in sorted(cand, reverse=True):
        if edge <= f <= int(len(a) / SR * FPS) - 1 - edge and all(abs(f - o) >= sep for o in out):
            out.append(f)
        if len(out) == k:
            break
    return sorted(out)


def spectrogram_png(a, t0, path):
    """Spectrogram + waveform of [t0, t0 + NSTRIP/FPS], one pixel column per time step, width NSTRIP*TW.
    Column x is centred at t0 + (x + 0.5) * dt. Dark = loud. Returns the suggested burst time (ms from t0)."""
    import cv2
    W = NSTRIP * TW; dur = NSTRIP / FPS; dt = dur / W
    win = int(0.010 * SR); nfft = 512; hann = np.hanning(win)
    pad = np.concatenate([np.zeros(nfft), a, np.zeros(nfft)])
    cols = []
    for x in range(W):
        c = int(round((t0 + (x + 0.5) * dt) * SR)) + nfft
        seg = pad[c - win // 2: c - win // 2 + win] * hann
        cols.append(np.abs(np.fft.rfft(seg, nfft)) ** 2)
    S = 10 * np.log10(np.array(cols).T + 1e-10)                           # (freq, time)
    top = S.max(); img = np.clip((S - (top - 70)) / 70, 0, 1)[::-1]      # high freq at top
    img = cv2.resize(img.astype(np.float32), (W, SPEC_H), interpolation=cv2.INTER_AREA)
    spec = (255 * (1 - img)).astype(np.uint8)
    # waveform band (peak per column)
    wave = np.full((WAVE_H, W), 255, np.uint8)
    peak = np.array([np.abs(pad[int(round((t0 + x * dt) * SR)) + nfft: int(round((t0 + (x + 1) * dt) * SR)) + nfft + 1]).max()
                     for x in range(W)])
    peak = peak / (peak.max() + 1e-9)
    for x in range(W):
        hgt = int(peak[x] * (WAVE_H // 2 - 1))
        wave[WAVE_H // 2 - hgt: WAVE_H // 2 + hgt + 1, x] = 70
    cv2.imwrite(str(path), np.vstack([wave, spec]))
    # burst suggestion: largest rise of 2 to 8 kHz energy after a quieter stretch (audio only, no video)
    f = np.fft.rfftfreq(nfft, 1 / SR); band = (f >= 2000) & (f <= 8000)
    hb = 10 * np.log10(np.array(cols)[:, band].sum(1) + 1e-10)
    lag = max(1, int(0.012 / dt)); score = np.full(W, -np.inf)
    for x in range(2 * lag, W):
        score[x] = hb[x] - hb[x - 2 * lag:x - lag].mean()
    return round(float((np.argmax(score) + 0.5) * dt * 1000), 1)


def crop_tiles(frames, s, cx, cy, w):
    import cv2
    idx = np.arange(s, s + NSTRIP)
    ok = np.isfinite(cx[idx]) if cx is not None else np.zeros(NSTRIP, bool)
    if ok.any():
        x0, y0, ww = np.median(cx[idx][ok]), np.median(cy[idx][ok]), np.median(w[idx][ok])
    else:
        x0, y0, ww = 112.0, 165.0, 60.0
    bw, bh = 2.0 * ww, 1.5 * ww
    H, Wd = frames[0].shape[:2]
    a = int(round(np.clip(x0 - bw / 2, 0, Wd - bw))); b = int(round(np.clip(y0 - bh / 2, 0, H - bh)))
    tiles = [cv2.resize(frames[i][b:b + int(bh), a:a + int(bw)], (TW, TH), interpolation=cv2.INTER_CUBIC) for i in idx]
    return np.hstack(tiles)


def ff(*args):
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-400:])


# ---------------------------------------------------------------- one clip
def build_item(it, src, lm_cache, out_clips):
    import cv2
    from scipy.io import wavfile
    rng = np.random.default_rng(h("gold1:item:" + it["blind"]) % 2**32)
    d = out_clips / it["blind"]; d.mkdir(parents=True, exist_ok=True)
    cap, frames = cv2.VideoCapture(str(src / "r100.mp4")), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    sr, a = wavfile.read(str(src / "r100.wav"))
    assert sr == SR, f"{src}: sample rate {sr}"
    a = a.astype(np.float32) / (32768.0 if a.dtype == np.int16 else 1.0)
    if a.ndim > 1:
        a = a.mean(1)
    a = shift_audio(a, it["shift_ms"])
    n = len(frames)
    lm = lm_cache
    if lm is not None:
        ap, cx, cy, w = aperture_and_mouth(lm)
        evs, src_kind = lip_events(ap), "lips"
    else:
        ap = cx = cy = w = None; evs, src_kind = [], "lips"
    if not evs:
        evs, src_kind = audio_events(a), "audio"
    cv2.imwrite(str(d / "face.jpg"), cv2.resize(frames[n // 2], (160, 160)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    events, starts = [], []
    for k, r in enumerate(evs):
        p = int(rng.integers(4, NSTRIP - 4))                       # where the opening sits in the strip: random
        s = int(np.clip(r - p, 0, n - NSTRIP))
        cv2.imwrite(str(d / f"e{k}.jpg"), crop_tiles(frames, s, cx, cy, w), [cv2.IMWRITE_JPEG_QUALITY, 88])
        guess = spectrogram_png(a, s / FPS, d / f"e{k}.png")
        events.append(dict(strip=f"e{k}.jpg", spec=f"e{k}.png", start_frame=s, burst_guess_ms=guess))
        starts.append(s)
    with tempfile.TemporaryDirectory() as tmp:
        def wav(ms):
            p = Path(tmp) / f"a{ms}.wav"
            wavfile.write(str(p), SR, (np.clip(shift_audio(a, ms), -1, 1) * 32767).astype(np.int16)); return p
        ff("-i", str(src / "r100.mp4"), "-i", str(wav(0)), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "23",
           "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart",
           str(d / "ctx.mp4"))
        names = list(rng.permutation(["va.mp4", "vb.mp4", "vc.mp4"]))
        files = dict(zip(("orig", "plus", "minus"), names))
        for kind, ms in (("orig", 0), ("plus", AFC_SHIFT_MS), ("minus", -AFC_SHIFT_MS)):
            ff("-i", str(src / "r100.mp4"), "-i", str(wav(ms)), "-filter_complex", "[0:v]setpts=2.0*PTS[v];[1:a]atempo=0.5[a]",
               "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "28", "-preset", "veryfast", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", str(d / files[kind]))
    trials = [("orig", "plus"), ("orig", "minus")]
    afc = []
    for a1, b1 in [trials[i] for i in rng.permutation(2)]:
        x, y = (a1, b1) if rng.random() < 0.5 else (b1, a1)
        afc.append(dict(x=files[x], y=files[y]))
    entry = dict(id=it["blind"], face="face.jpg", ctx="ctx.mp4", events=events, afc=afc, afc_always=bool(it["afc_always"]))
    key = dict(blind=it["blind"], uid=it["uid"], shift_ms=it["shift_ms"], catch_of=it["catch_of"], afc_always=it["afc_always"],
               n_frames=n, mp_ok=lm is not None and np.isfinite(ap).mean() >= 0.8 if lm is not None else False,
               event_src=src_kind if evs else "none", n_events=len(evs), release_frames=";".join(map(str, evs)),
               strip_starts=";".join(map(str, starts)), afc_orig=files["orig"], afc_plus=files["plus"], afc_minus=files["minus"],
               afc_trials=";".join(f"{t['x']}|{t['y']}" for t in afc), source=str(src))
    return entry, key


def landmarks_for(src):
    try:
        import cv2
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import common
        cap, fr = cv2.VideoCapture(str(src / "r100.mp4")), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(f)
        return common.mp_landmarks(fr)
    except Exception as e:                                    # no MediaPipe: audio fallback, logged in the key
        print("landmarks failed", src, repr(e)[:200], flush=True)
        return None


def work(args):
    group, out_clips = args            # all items of one uid (original + catch copy) share landmarks
    src = Path(group[0][1])
    lm = landmarks_for(src)
    res = []
    for it, _ in group:
        try:
            res.append(build_item(it, src, lm, out_clips))
        except Exception as e:
            print("FAILED", it["blind"], it["uid"], repr(e)[:300], flush=True)
            res.append((None, dict(blind=it["blind"], uid=it["uid"], error=repr(e)[:300])))
    return res


def find_src(uid, dirs):
    for d in dirs:
        p = Path(d) / uid
        if (p / "r100.mp4").exists() and (p / "r100.wav").exists():
            return p
    return None


def main(argv):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    man_p, out = argv[0], Path(argv[1])
    opt = lambda k, dflt: argv[argv.index(k) + 1] if k in argv else dflt
    langs = opt("--langs", "en,ja,ko,zh").split(",")
    n_per, catch, nj, smoke = int(opt("--n-per-lang", 100)), float(opt("--catch-frac", 0.1)), int(opt("--nj", 8)), int(opt("--smoke", 0))
    dirs = [d for d in os.environ.get("VERSION_DIRS", "").split(":") if d]
    man = pd.read_csv(man_p, dtype=str)
    if "dataset" not in man or "split" not in man:
        sys.exit("manifest needs uid, dataset, lang, speaker_id, split")
    man = man[[find_src(u, dirs) is not None for u in man.uid]] if dirs else man
    s, items = sample(man, langs, n_per if not smoke else smoke, catch)
    meta = s.set_index("uid")[["dataset", "lang", "speaker_id"]].to_dict("index")
    bundle = out / "bundle"; clips = bundle / "clips"
    if bundle.exists():
        shutil.rmtree(bundle)
    clips.mkdir(parents=True)
    groups = {}
    for it in items:
        groups.setdefault(it["uid"], []).append((it, str(find_src(it["uid"], dirs))))
    entries, keys = {}, []
    with ProcessPoolExecutor(nj) as ex:
        for res in ex.map(work, [(g, clips) for g in groups.values()]):
            for e, k in res:
                k.update(meta[k["uid"]]); keys.append(k)
                if e:
                    entries[e["id"]] = e
    order = [it["blind"] for it in items if it["blind"] in entries]
    mani = dict(version=VERSION_TAG, fps=FPS, nstrip=NSTRIP, tile=[TW, TH], spec_h=SPEC_H, wave_h=WAVE_H,
                afc_shift_ms=AFC_SHIFT_MS, n_items=len(order), items=[entries[b] for b in order])
    (bundle / "manifest.json").write_text(json.dumps(mani))
    lab = Path(__file__).resolve().parent.parent / "research" / "gold" / "labeller.html"
    if lab.exists():
        shutil.copy(lab, bundle / "labeller.html")
    kdf = pd.DataFrame(keys).sort_values("blind")
    kdf.to_csv(out / "gold_key.csv", index=False)
    tar = out / f"{VERSION_TAG.replace('_', '_bundle_')}.tar"
    with tarfile.open(tar, "w") as tf:
        tf.add(bundle, arcname=VERSION_TAG)
    ok = kdf[kdf.get("error").isna()] if "error" in kdf else kdf
    lines = [f"# Gold bundle {VERSION_TAG}", "", f"items {len(order)} (failed {len(kdf) - len(ok)}), tar {tar} "
             f"({tar.stat().st_size / 1e6:.0f} MB)", "", "| lang | dataset | clips | catch | lip events | audio-fallback | no events |",
             "|---|---|---|---|---|---|---|"]
    for (lg, ds), g in ok.groupby(["lang", "dataset"]):
        orig = g[g.catch_of.fillna("") == ""]
        lines.append(f"| {lg} | {ds} | {len(orig)} | {len(g) - len(orig)} | {(orig.event_src == 'lips').sum()} | "
                     f"{(orig.event_src == 'audio').sum()} | {(orig.event_src == 'none').sum()} |")
    lines += ["", f"mean events per clip {ok.n_events.mean():.2f}; MediaPipe ok {ok.mp_ok.mean():.0%}"]
    (out / "summary.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
    res = os.environ.get("RESULTS")
    if res:
        Path(res).mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "summary.md", Path(res) / "summary.md")
        # the key stays on scratch until labelling is done (SHIP_KEY=1 brings it back); only its hash leaves now
        (Path(res) / "gold_key.sha256").write_text(hashlib.sha256((out / "gold_key.csv").read_bytes()).hexdigest() + "\n")
        if os.environ.get("SHIP_KEY") == "1":
            shutil.copy(out / "gold_key.csv", Path(res) / "gold_key.csv")
        shutil.copy(bundle / "manifest.json", Path(res) / "bundle_manifest.json")


def selftest():
    """Event finder and burst suggestion on synthetic signals."""
    ap = 0.2 + 0.08 * np.sin(np.arange(125) / 2.0)
    for r in (20, 60, 100):
        ap[r - 3:r] = 0.01
    ev = lip_events(ap)
    assert ev == [20, 60, 100], ev
    a = np.random.default_rng(0).normal(0, 0.003, SR * 5).astype(np.float32)
    t_b = 2.0                                                                   # burst at 2.000 s
    a[int(t_b * SR):int(t_b * SR) + 400] += np.random.default_rng(1).normal(0, 0.3, 400)
    with tempfile.TemporaryDirectory() as tmp:
        g = spectrogram_png(a, 1.8, Path(tmp) / "s.png")
    assert abs(g - 200) < 8, g
    assert abs(audio_events(a)[0] - 50) <= 1
    b = shift_audio(a, 80); assert np.argmax(np.abs(b)) - np.argmax(np.abs(a)) == 1280
    print("selftest ok: events", ev, "burst guess", g, "ms (true 200)")


if __name__ == "__main__":
    selftest() if sys.argv[1] == "selftest" else main(sys.argv[1:])

"""Audio-side visible-articulation count and judge-free closure timing (PREREG_MODERN.md, M3/M4).

python zipa_ev.py --sample dev.csv(uid,vdir,flat) --model zipa/model.onnx --tokens zipa/tokens.txt \
    --mp_model face_landmarker.task --code_root CODE --out zipa_dev.csv
ZIPA-Cr-small (Zipformer CR-CTC, 64M, 88 languages, CC BY 4.0) gives frame-level IPA phone posteriors from
audio alone. Per clip:
  phone_rate  greedy-decoded phones per second of clip (speech_s: seconds whose blank posterior < 0.5)
  vis_rate    decoded phones with a visible lip gesture per second of clip (vis_share: per phone): bilabials (p b m and
              implosive/fricative variants), labiodentals (f v), rounded vowels and glides (u o y ...)
  bil_rate, lab_rate, rnd_rate  the three parts of vis_rate
  closure_lag judge-free offset: lag (frames, audio relative to video) maximising the correlation of
              the bilabial posterior trace with lip closure (minus MediaPipe inner-lip aperture), |lag|<=15
  closure_r   that peak correlation; closure_lag counts as reliable only when closure_r >= 0.2 (fixed in advance)
CPU only. Fbank as ZIPA's own inference (lhotse 80-dim); falls back to torchaudio kaldi fbank if lhotse
is missing (column fbank says which).
"""
import argparse, os, sys, time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FPS, SR, LAGS, load_clip, resample_rows, stem_of  # noqa: E402

BIL = {"p", "b", "m", "ɓ", "ɸ", "β", "ʙ", "pʰ", "bʱ", "mː", "pː", "bː"}
LAB = {"f", "v", "ɱ", "ʋ", "fː", "vː"}
RND = {"u", "o", "ɔ", "y", "ø", "ʉ", "w", "ɥ", "ʊ", "œ", "ɒ", "ʏ", "ɵ", "uː", "oː", "ɔː", "yː", "øː"}


def fbank_fn():
    try:
        from lhotse.features.kaldi.extractors import Fbank, FbankConfig
        ex = Fbank(FbankConfig(num_filters=80, dither=0.0, snip_edges=False))
        import torch
        return (lambda x: ex.extract_batch([torch.from_numpy(x).float()], sampling_rate=SR)[0].numpy()), "lhotse"
    except Exception:                                                   # noqa: BLE001
        import torch, torchaudio
        def f(x):
            return torchaudio.compliance.kaldi.fbank(torch.from_numpy(x).float()[None] * 32768, num_mel_bins=80,
                                                     dither=0.0, snip_edges=False, sample_frequency=SR,
                                                     energy_floor=1e-10).numpy()
        return f, "torchaudio"


def xcorr_lag(b, ap):
    """Lag k maximising corr(b[t + k], closure[t]); b = bilabial posterior, closure = -aperture (z-scored)."""
    ok = np.isfinite(ap)
    if ok.mean() < 0.8 or np.nanstd(ap) < 1e-6 or np.std(b) < 1e-6:
        return np.nan, np.nan
    ap = np.where(ok, ap, np.nanmean(ap))
    c = -(ap - ap.mean()) / ap.std()
    bz = (b - b.mean()) / b.std()
    T, best = len(c), (np.nan, -np.inf)
    for k in LAGS:
        lo, hi = max(0, -k), min(T, T - k)
        if hi - lo < 25:
            continue
        r = float(np.corrcoef(bz[lo + k:hi + k], c[lo:hi])[0, 1])
        if r > best[1]:
            best = (int(k), r)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", required=True); ap.add_argument("--mp_model", default="")
    ap.add_argument("--code_root", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    vocab = {}
    for line in open(a.tokens, encoding="utf-8"):
        p = line.split()
        if len(p) == 2:
            vocab[int(p[1])] = p[0]
    cls = {k: [i for i, t in vocab.items() if t in s] for k, s in (("bil", BIL), ("lab", LAB), ("rnd", RND))}
    print("visible token ids:", {k: [vocab[i] for i in v] for k, v in cls.items()}, flush=True)
    fb, fbname = fbank_fn()
    mp_ap = None
    if a.mp_model and os.path.exists(a.mp_model):
        sys.path.insert(0, os.path.join(a.code_root, "fix"))
        from extract import mp_aperture
        mp_ap = lambda fr: mp_aperture(fr, a.mp_model)                 # noqa: E731
    S = pd.read_csv(a.sample, dtype=str)
    if a.limit:
        S = S.head(a.limit)
    rows, t0 = [], time.time()
    for i, r in enumerate(S.itertuples()):
        rec = dict(uid=r.uid, fbank=fbname)
        try:
            fr, au = load_clip(stem_of(r.vdir, r.uid, str(r.flat) == "1"))
            T = len(fr)
            x = fb(au)[None].astype(np.float32)
            lp = sess.run(None, {"x": x, "x_lens": np.array([x.shape[1]], np.int64)})[0][0]   # [T', V] log-probs
            P = np.exp(lp - lp.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
            Pv = resample_rows(P, T)                                                         # 25 fps
            speech = float((Pv[:, 0] < 0.5).sum()) / FPS
            ids = lp.argmax(1); dec = [int(t) for j, t in enumerate(ids) if t != 0 and (j == 0 or t != ids[j - 1])]
            toks = [vocab.get(t, "") for t in dec]
            toks = [t for t in toks if t not in ("▁", "", "<unk>", "<sos/eos>")]
            n = {k: sum(t in s for t in toks) for k, s in (("bil", BIL), ("lab", LAB), ("rnd", RND))}
            den = T / FPS                                         # clips are speech segments: rate per second of clip
            rec.update(T=T, speech_s=speech, n_phones=len(toks), phone_rate=len(toks) / den,
                       vis_share=(n["bil"] + n["lab"] + n["rnd"]) / max(len(toks), 1), phones=" ".join(toks)[:400],
                       vis_rate=(n["bil"] + n["lab"] + n["rnd"]) / den, bil_rate=n["bil"] / den,
                       lab_rate=n["lab"] / den, rnd_rate=n["rnd"] / den, frames_per_s_out=len(lp) / (T / FPS))
            if mp_ap is not None:
                apt = mp_ap(fr)
                b = Pv[:, cls["bil"]].sum(1)
                if apt is not None:
                    from scipy.ndimage import gaussian_filter1d
                    lag, rr = xcorr_lag(gaussian_filter1d(b, 1.0), apt)
                    rec.update(closure_lag=lag, closure_r=rr, aper_nan=float(np.isnan(apt).mean()),
                               aper_speed=float(np.nanmean(np.abs(np.diff(apt)))))
            rec["ok"] = True
        except Exception as e:                                                               # noqa: BLE001
            rec.update(ok=False, err=f"{type(e).__name__}: {str(e)[:200]}")
        rows.append(rec)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(S)} clips, {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    D = pd.DataFrame(rows)
    print(f"zipa done: {int(D.ok.sum())} ok of {len(D)}, {time.time() - t0:.0f} s", flush=True)
    sys.exit(0 if D.ok.mean() > 0.95 else 1)


if __name__ == "__main__":
    main()

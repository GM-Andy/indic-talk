"""Replace MMS_FA phone times with Montreal Forced Aligner (MFA) times for the viseme test.

Why: MMS_FA is a CTC aligner. Its letter spans average ~40 ms and sit on acoustic events,
so silent lip closures before /p b m/ fall in gaps. MFA (HMM-GMM, models phone duration)
gives contiguous phone intervals. See PREREG_VISEME.md section 9.

Three steps (the MFA step runs in its own conda env, the others in the main env):
  python 20_mfa_phones.py corpus  --results R --versions V --corpus C   # whisper -> C/{en,ja}/<spk>/<uid>.wav/.lab (+ ja dict)
  mfa align C/en english_us_arpa.dict english_us_arpa.zip C/en_out --clean --beam 100 --retry_beam 400
  mfa align C/ja C/ja_dict.txt japanese_mfa.zip C/ja_out --clean --beam 100 --retry_beam 400
  python 20_mfa_phones.py features --results R --corpus C --out OUT     # TextGrids -> OUT/viseme_phones.csv, viseme_windows.csv
`features` keeps every SyncNet and lip-motion column of R/viseme_windows.csv and recomputes only
the phone-class columns. Then run 19_viseme_match.py --results OUT.
Japanese: pyopenjtalk words -> MFA phones (a custom per-corpus dictionary), so no tokenizer is needed.
"""
import argparse
import os
import re
import sys


def _link(src, dst):
    try:
        os.link(src, dst)
    except OSError:           # hard links to another user's files are refused: symlink instead
        os.symlink(os.path.abspath(src), dst)

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import viseme  # noqa: E402

# ------------------------------------------------------------------ Japanese phones
JA_CONS = {"k": "k", "ky": "c", "g": "ɡ", "gy": "ɟ", "s": "s", "sh": "ɕ", "z": "dz", "j": "dʑ",
           "t": "t", "ty": "tʲ", "ch": "tɕ", "ts": "ts", "d": "d", "dy": "dʲ", "n": "n", "ny": "ɲ",
           "h": "h", "hy": "ç", "f": "ɸ", "b": "b", "by": "bʲ", "p": "p", "py": "pʲ", "m": "m",
           "my": "mʲ", "y": "j", "r": "ɾ", "ry": "ɾʲ", "w": "w", "v": "v", "N": "ɴ"}
JA_VOW = {"a": "a", "i": "i", "u": "ɯ", "e": "e", "o": "o"}
JA_DEVOICED = {"i": "i̥", "u": "ɯ̥"}
CENTRAL_U_AFTER = {"s", "ts", "dz"}            # MFA writes u after s, ts, z as ɨ
PALATAL_BEFORE_I = {"k": "c", "ɡ": "ɟ", "n": "ɲ", "h": "ç", "m": "mʲ", "ɾ": "ɾʲ", "b": "bʲ", "p": "pʲ"}
GEM = {"k", "p", "t", "s", "ɕ", "tɕ", "ts", "c", "ɡ", "d", "b", "dz", "dʑ", "h", "m", "n", "ɾ", "ɸ"}


def ja_word_phones(oj):
    """pyopenjtalk phones of one word -> MFA japanese_mfa phones."""
    out, i = [], 0
    while i < len(oj):
        p = oj[i]
        if p == "cl":                               # geminate: lengthen the next consonant
            nxt = JA_CONS.get(oj[i + 1]) if i + 1 < len(oj) else None
            if nxt in GEM:
                out.append(nxt + "ː"); i += 2; continue
            out.append("ʔ"); i += 1; continue
        if p.lower() in JA_VOW:
            v, dev = p.lower(), p.isupper()
            prev = out[-1].rstrip("ː") if out else ""
            if v == "u" and prev in CENTRAL_U_AFTER:
                ipa = "ɨ̥" if dev else "ɨ"
            elif dev and v in JA_DEVOICED:
                ipa = JA_DEVOICED[v]
            else:
                ipa = JA_VOW[v]
            if out and out[-1] == ipa and ipa in ("a", "i", "ɯ", "e", "o", "ɨ"):
                out[-1] = ipa + "ː"                 # long vowel
            elif v == "u" and out and out[-1] == "o":
                out[-1] = "oː"                      # ou -> oː, as MFA dictionaries write it
            else:
                out.append(ipa)
            i += 1; continue
        if p in JA_CONS:
            c = JA_CONS[p]
            if i + 1 < len(oj) and oj[i + 1] in ("i", "I"):
                c = PALATAL_BEFORE_I.get(c, c)      # MFA writes ki, ni, hi, mi, ri as c, ɲ, ç, mʲ, ɾʲ
            out.append(c)
        i += 1
    return out


JA_CLASS_IPA = {"p": "bilabial", "b": "bilabial", "m": "bilabial", "pʲ": "bilabial",
                "bʲ": "bilabial", "mʲ": "bilabial",
                "ɸ": "labiodental", "ɸʲ": "labiodental", "v": "labiodental", "vʲ": "labiodental",
                "o": "rounded", "w": "rounded",
                "ɯ": "compressed", "ɯ̥": "compressed", "ɨ": "compressed", "ɨ̥": "compressed",
                "a": "open", "i": "spread", "i̥": "spread", "e": "spread",
                "ɕ": "protruded", "tɕ": "protruded", "dʑ": "protruded", "ʑ": "protruded"}


def phone_class(lang, ph):
    if lang == "en":
        return viseme.phone_class("en", ph)
    return JA_CLASS_IPA.get(ph.rstrip("ː"), "other")


# ------------------------------------------------------------------ step 1: corpus
def corpus(a):
    from faster_whisper import WhisperModel
    import pyopenjtalk
    dev = os.environ.get("DEVICE", "cuda")
    wm = WhisperModel(os.environ.get("WHISPER_MODEL", "large-v3"), device=dev,
                      compute_type="float16" if dev == "cuda" else "int8")
    w = pd.read_csv(Path(a.results) / "viseme_windows.csv", usecols=["uid", "language", "speaker_id"],
                    dtype={"uid": str, "speaker_id": str}).drop_duplicates("uid")
    C = Path(a.corpus)
    ja_dict = {}
    for r in w.itertuples():
        d = C / r.language / str(r.speaker_id)
        d.mkdir(parents=True, exist_ok=True)
        if (d / f"{r.uid}.lab").exists():
            continue
        src = Path(a.versions) / r.uid / f"{a.version}.wav"
        segs, _ = wm.transcribe(str(src), language=r.language, beam_size=5, vad_filter=False)
        text = " ".join(s.text.strip() for s in segs).strip()
        if r.language == "en":
            lab = " ".join(re.findall(r"[a-z']+", text.lower()))
        else:
            toks = []
            for nj in pyopenjtalk.run_frontend(text):
                word = re.sub(r"\s", "", nj["string"])
                ph = [] if nj["pos"] == "記号" else ja_word_phones(pyopenjtalk.g2p(word).split())
                if not word or not ph:
                    continue
                key = f"w{len(ja_dict):05d}"           # ASCII word ids keep MFA's text normaliser out
                ja_dict[key] = ph
                toks.append(key)
            lab = " ".join(toks)
        (d / f"{r.uid}.wav").exists() or _link(src, d / f"{r.uid}.wav")
        (d / f"{r.uid}.lab").write_text(lab + "\n")
        (d / f"{r.uid}.txt.orig").write_text(text + "\n")
        print(f"{r.uid}: {len(lab.split())} words", flush=True)
    if ja_dict:
        with open(C / "ja_dict.txt", "a") as f:
            for k, ph in ja_dict.items():
                f.write(f"{k}\t{' '.join(ph)}\n")


# ------------------------------------------------------------------ step 2: TextGrid -> phones
def read_phone_tier(tg):
    """Minimal long-format TextGrid reader: the 'phones' tier -> list of (start, end, label)."""
    txt = Path(tg).read_text(encoding="utf-8")
    tier = txt.split('name = "phones"')[1].split("item [")[0]
    iv = re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*?)"', tier)
    return [(float(s), float(e), t) for s, e, t in iv]


def features(a):
    R, C, O = Path(a.results), Path(a.corpus), Path(a.out)
    O.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(R / "viseme_windows.csv", dtype={"uid": str})
    tg = {p.stem: p for L in ("en", "ja") for p in (C / f"{L}_out").rglob("*.TextGrid")}
    rows_p, out, miss = [], [], []
    for uid, g in w.groupby("uid", sort=False):
        lang = g.language.iloc[0]
        if uid not in tg:
            miss.append(uid); continue
        ph = []
        for s, e, t in read_phone_tier(tg[uid]):
            if t in ("", "sil", "sp"):
                continue
            label = "f" if t.rstrip("ː").startswith("ɸ") else t   # lets the f-as-rounded sensitivity find it
            ph.append(dict(phone=label, cls=phone_class(lang, t), start_s=s, end_s=e))
        rows_p += [dict(uid=uid, language=lang, **p) for p in ph]
        off, n = int(g.offset.iloc[0]), int(g.win.max()) + 1
        feats = viseme.window_features(ph, n + viseme.WIN + 50, off)
        g = g.copy()
        g["n_phones"] = len(ph)
        for i, r in g.iterrows():
            f = feats[int(r.win)] if int(r.win) < len(feats) else None
            if f is not None:
                for k, v in f.items():
                    g.at[i, k] = v
        out.append(g)
    pd.concat(out).to_csv(O / "viseme_windows.csv", index=False)
    pd.DataFrame(rows_p).to_csv(O / "viseme_phones.csv", index=False)
    print(f"aligned clips: {len(out)}, not aligned by MFA (dropped): {len(miss)} {miss}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["corpus", "features"])
    ap.add_argument("--results", required=True)
    ap.add_argument("--versions", default=str(Path(os.environ.get("WORK", ".")) / "versions"))
    ap.add_argument("--version", default=os.environ.get("VERSION", "r100"))
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    corpus(a) if a.step == "corpus" else features(a)

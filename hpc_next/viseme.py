"""Phone and viseme labels for the viseme-matched window test (PREREG_VISEME.md).

CPU only, no torch. Used by 17_viseme_windows.sbatch (alignment + scoring) and
19_viseme_match.py (analysis).

Why this exists: 09_phonetic.sbatch romanises Japanese with uroman, which reads kanji with
Mandarin readings (東京 -> "dongjing", 日本語 -> "ribenyu"), and it labels English by
spelling ("phone" counts as p). Its labial and rounding shares are therefore not phone
measures. Here Japanese goes through pyopenjtalk (proper readings, phone level) and English
through CMUdict (ARPAbet). Each phone is then written as a short Latin-letter string so the
same acoustic aligner (torchaudio MMS_FA) times both languages.
"""
import re

import numpy as np

FPS = 25.0
WIN = 5                      # SyncNet v2 window: 5 video frames = 0.2 s
PAUSE_S = 0.25               # a gap this long between aligned phones counts as a pause

# ------------------------------------------------------------------ viseme classes
# One shared class set for both languages. Classes describe what the lips do.
CLASSES = ("bilabial", "labiodental", "rounded", "compressed", "open", "spread",
           "protruded", "other", "sil")

EN_CLASS = {
    "P": "bilabial", "B": "bilabial", "M": "bilabial",
    "F": "labiodental", "V": "labiodental",
    "W": "rounded", "UW": "rounded", "UH": "rounded", "OW": "rounded", "AO": "rounded",
    "OY": "rounded",
    "AA": "open", "AE": "open", "AH": "open", "AW": "open", "AY": "open",
    "IY": "spread", "IH": "spread", "EH": "spread", "EY": "spread",
    "SH": "protruded", "ZH": "protruded", "CH": "protruded", "JH": "protruded",
    "R": "protruded", "ER": "protruded",
}
JA_CLASS = {
    "p": "bilabial", "b": "bilabial", "m": "bilabial",
    "py": "bilabial", "by": "bilabial", "my": "bilabial",
    "f": "labiodental",      # Japanese f is bilabial [ɸ] before u; sensitivity run moves it
    "v": "labiodental",
    "w": "rounded", "o": "rounded",
    "u": "compressed",       # Japanese u is compressed [ɯᵝ], not rounded; sensitivity run merges it
    "a": "open",
    "i": "spread", "e": "spread",
    "sh": "protruded", "ch": "protruded", "j": "protruded",
    "pau": "sil", "sil": "sil",
}

# Latin letters the MMS_FA tokenizer knows, one short string per phone.
EN_LETTERS = {
    "AA": "a", "AE": "a", "AH": "a", "AO": "o", "AW": "au", "AY": "ai", "B": "b", "CH": "ch",
    "D": "d", "DH": "d", "EH": "e", "ER": "er", "EY": "ei", "F": "f", "G": "g", "HH": "h",
    "IH": "i", "IY": "i", "JH": "j", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ng",
    "OW": "o", "OY": "oi", "P": "p", "R": "r", "S": "s", "SH": "sh", "T": "t", "TH": "t",
    "UH": "u", "UW": "u", "V": "v", "W": "w", "Y": "y", "Z": "z", "ZH": "j",
}
# Plain letters for English words missing from CMUdict (counted as OOV and reported).
EN_FALLBACK = {c: c.upper() for c in "bdfgklmnprstvwz"}
EN_FALLBACK.update({"a": "AE", "e": "EH", "i": "IH", "o": "AO", "u": "AH", "y": "IY",
                    "c": "K", "h": "HH", "j": "JH", "q": "K", "x": "K"})


def phone_class(lang, ph):
    if lang == "en":
        return EN_CLASS.get(re.sub(r"\d", "", ph), "other")
    return JA_CLASS.get(ph, "other")


# ------------------------------------------------------------------ text -> phones
_CMU = None


def _cmu():
    global _CMU
    if _CMU is None:
        import cmudict
        _CMU = cmudict.dict()
    return _CMU


def g2p_en(text):
    """-> list of words, each a list of ARPAbet phones (stress removed), and the OOV count."""
    words, oov = [], 0
    for w in re.findall(r"[a-z']+", text.lower()):
        prons = _cmu().get(w) or _cmu().get(w.strip("'"))
        if prons:
            words.append([re.sub(r"\d", "", p) for p in prons[0]])
        else:
            oov += 1
            ph = [EN_FALLBACK[c] for c in w if c in EN_FALLBACK]
            if ph:
                words.append(ph)
    return words, oov


def g2p_ja(text):
    """-> list of chunks (split at pauses), each a list of pyopenjtalk phones, and 0 OOV.

    Devoiced vowels (A I U E O) are lower-cased; they keep their lip shape.
    """
    import pyopenjtalk
    phones = pyopenjtalk.g2p(text).split()
    chunks, cur = [], []
    for p in phones:
        if p == "pau":
            if cur:
                chunks.append(cur)
            cur = []
            continue
        cur.append(p.lower() if p in "AIUEO" else p)
    if cur:
        chunks.append(cur)
    return chunks, 0


def g2p(text, lang):
    return g2p_en(text) if lang == "en" else g2p_ja(text)


def letters(lang, ph, nxt=None):
    """Latin-letter string for one phone, for the MMS_FA tokenizer."""
    if lang == "en":
        return EN_LETTERS.get(ph, ph.lower())
    if ph == "N":
        return "n"
    if ph == "cl":                       # geminate closure: doubled next consonant, as in romaji
        return (letters("ja", nxt)[0] if nxt and nxt not in "aiueoN" else "q")
    return ph


def to_tokens(words, lang):
    """-> list of letter-strings (one per word, for the tokenizer) and per word the letter
    count of each phone, so letter spans can be grouped back into phones."""
    out_words, counts = [], []
    for w in words:
        s, c = "", []
        for i, ph in enumerate(w):
            lt = letters(lang, ph, w[i + 1] if i + 1 < len(w) else None)
            lt = re.sub(r"[^a-z']", "", lt) or "q"
            s += lt
            c.append(len(lt))
        out_words.append(s)
        counts.append(c)
    return out_words, counts


def group_spans(words, counts, letter_spans, lang, rate=50.0):
    """letter_spans: per word, a list of (start_frame, end_frame) at `rate` Hz, one per letter.
    -> list of dicts (phone, cls, start_s, end_s)."""
    rows = []
    for w, c, sp in zip(words, counts, letter_spans):
        k = 0
        for ph, n in zip(w, c):
            seg = sp[k:k + n]
            k += n
            if not seg:
                continue
            rows.append(dict(phone=ph, cls=phone_class(lang, ph),
                             start_s=seg[0][0] / rate, end_s=seg[-1][1] / rate))
    # CTC spans are peaky (often one 20 ms frame per letter) and leave blank gaps between
    # phones. A gap under PAUSE_S is not a pause, so it is split at its midpoint between
    # the two neighbouring phones. Longer gaps stay silence.
    for a, b in zip(rows, rows[1:]):
        if 0 < b["start_s"] - a["end_s"] < PAUSE_S:
            mid = (a["end_s"] + b["start_s"]) / 2
            a["end_s"], b["start_s"] = mid, mid
    return rows


# ------------------------------------------------------------------ window features
def class_timeline(phones, n_frames, fs=100.0):
    """Phone list -> class index per 10 ms bin (silence where no phone)."""
    n = int(np.ceil(n_frames / FPS * fs)) + 1
    tl = np.full(n, CLASSES.index("sil"), dtype=np.int8)
    onsets = np.zeros(n, dtype=np.int8)
    for p in phones:
        a, b = int(round(p["start_s"] * fs)), int(round(p["end_s"] * fs))
        a, b = max(a, 0), min(max(b, a + 1), n)
        if a >= n:
            continue
        tl[a:b] = CLASSES.index(p["cls"])
        onsets[a] = 1
    return tl, onsets


def window_features(phones, n_frames, offset=0, fs=100.0, merge_u=False, f_as_rounded=False):
    """Per SyncNet window i (video frames i..i+4), the class shares of the matching audio span.

    SyncNet compares video window i with audio window i - offset at the clip's best offset
    (calc_pdist: audio index i + j - vshift, offset = vshift - j*). Audio window k covers
    [k / 25, (k + 5) / 25] s.
    """
    ph = []
    for p in phones:
        q = dict(p)
        if merge_u and q["cls"] == "compressed":
            q["cls"] = "rounded"
        if f_as_rounded and q["phone"] == "f":
            q["cls"] = "rounded"
        ph.append(q)
    tl, on = class_timeline(ph, n_frames + abs(int(offset)) + WIN, fs)
    step = fs / FPS                                  # 4 bins per video frame
    rows = []
    for i in range(max(n_frames - WIN, 0)):
        k = i - int(offset)
        a, b = int(round(k * step)), int(round((k + WIN) * step))
        if a < 0 or b > len(tl):
            rows.append(None)
            continue
        seg = tl[a:b]
        share = np.bincount(seg, minlength=len(CLASSES)) / len(seg)
        r = {f"sh_{c}": share[j] for j, c in enumerate(CLASSES)}
        r["n_onsets"] = int(on[a:b].sum())
        rows.append(r)
    return rows


def motion_features(aperture, i):
    """Lip motion in video frames i..i+4 from a per-frame aperture series (MediaPipe)."""
    w = aperture[i:i + WIN]
    if len(w) < WIN or np.isnan(w).any():
        return dict(ap_range=np.nan, ap_speed=np.nan, ap_mean=np.nan)
    return dict(ap_range=float(w.max() - w.min()), ap_speed=float(np.abs(np.diff(w)).mean()),
                ap_mean=float(w.mean()))


# ------------------------------------------------------------------ clip-level controls
EN_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
JA_MORA_NUCLEI = {"a", "i", "u", "e", "o", "N", "cl"}


def speech_time(phones):
    """Time from the first to the last aligned phone, minus pauses >= PAUSE_S."""
    if not phones:
        return 0.0
    p = sorted(phones, key=lambda r: r["start_s"])
    total = p[-1]["end_s"] - p[0]["start_s"]
    for a, b in zip(p, p[1:]):
        gap = b["start_s"] - a["end_s"]
        if gap >= PAUSE_S:
            total -= gap
    return max(total, 0.0)


def clip_controls(phones, lang):
    """Clip-level phonetic controls from phone rows (en and ja only).

    Rates divide by speech time (first to last phone, pauses removed), not by the sum of
    aligned span lengths, which is what made the old rates two to four times too high.
    """
    st = speech_time(phones)
    if st <= 0:
        return None
    dur = lambda cls: sum(r["end_s"] - r["start_s"] for r in phones if r["cls"] in cls)
    nuclei = (sum(r["phone"] in EN_VOWELS for r in phones) if lang == "en"
              else sum(r["phone"] in JA_MORA_NUCLEI for r in phones))
    return dict(speech_s=st, n_phones=len(phones), phone_rate=len(phones) / st,
                syll_rate=nuclei / st, morae_rate=(nuclei / st) if lang == "ja" else float("nan"),
                labial_share=dur({"bilabial"}) / st,
                labiodental_share=dur({"labiodental"}) / st,
                rounding_share=dur({"rounded"}) / st,
                rounding_u_share=dur({"rounded", "compressed"}) / st,
                bilabial_rate=sum(r["cls"] == "bilabial" for r in phones) / st)

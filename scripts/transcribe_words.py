"""Word-level transcripts with timestamps (Whisper), with each word tagged by script.

For Hinglish, Whisper tends to write English words in Devanagari when forced to Hindi. A short
code-mixed initial prompt nudges it to keep English words in Latin script, which is what the
code-switch test (analyze_codeswitch.py) uses as its word-level language label. Spot-check a sample
by ear before trusting the labels.

Output: JSONL, one line per clip: words [{w, start, end, script}], counts, code-mixing index (CMI).
"""

import argparse
import csv
import json
import os
import sys
import unicodedata

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lipaudit import media  # noqa: E402

PROMPT = "तो आज हम machine learning के बारे में बात करेंगे, और ये concept बहुत important है।"


def script_of(word):
    """'deva', 'latin' or 'other' by majority of letters."""
    counts = {"deva": 0, "latin": 0}
    for ch in word:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if name.startswith("DEVANAGARI"):
            counts["deva"] += 1
        elif name.startswith("LATIN"):
            counts["latin"] += 1
    if not any(counts.values()):
        return "other"
    return max(counts, key=counts.get)


def cmi(n_deva, n_latin):
    """Code-Mixing Index (Das and Gambäck 2014) over language-tagged words: 0 = monolingual, 50 = even mix."""
    n = n_deva + n_latin
    return 0.0 if n == 0 else 100.0 * (1 - max(n_deva, n_latin) / n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True, help="JSONL path; existing clips are skipped")
    p.add_argument("--model", default="large-v3")
    p.add_argument("--languages", default="Hindi", help="comma list of manifest languages to transcribe")
    p.add_argument("--force-lang", default="hi", help="Whisper language code, or 'auto'")
    args = p.parse_args()

    import whisper  # openai-whisper, MIT

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(args.model, device=device)
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["clip_id"] for l in open(args.out)}
    langs = set(args.languages.split(","))
    rows = [r for r in csv.DictReader(open(args.manifest)) if r["language"] in langs and r["clip_id"] not in done]
    print(f"{len(rows)} clips to transcribe on {device}", flush=True)
    with open(args.out, "a") as fh:
        for n, r in enumerate(rows):
            start = float(r["start"]) if r.get("start") else None
            dur = float(r["duration"]) if r.get("duration") else None
            audio = media.load_audio(r.get("audio") or r["video"], start, dur).astype("float32") / 32768.0
            res = model.transcribe(audio, language=None if args.force_lang == "auto" else args.force_lang,
                                   initial_prompt=PROMPT, word_timestamps=True, condition_on_previous_text=False,
                                   fp16=(device == "cuda"))
            words = [{"w": w["word"].strip(), "start": round(w["start"], 3), "end": round(w["end"], 3),
                      "script": script_of(w["word"])}
                     for seg in res["segments"] for w in seg.get("words", [])]
            nd = sum(w["script"] == "deva" for w in words)
            nl = sum(w["script"] == "latin" for w in words)
            rec = {"clip_id": r["clip_id"], "language": r["language"], "speaker": r.get("speaker", ""),
                   "whisper_lang": res.get("language"), "text": res["text"].strip(), "words": words,
                   "n_deva": nd, "n_latin": nl, "cmi": round(cmi(nd, nl), 1)}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{n + 1}/{len(rows)}] {r['clip_id']} deva={nd} latin={nl} cmi={rec['cmi']}", flush=True)


if __name__ == "__main__":
    main()

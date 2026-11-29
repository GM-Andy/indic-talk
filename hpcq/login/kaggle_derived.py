#!/usr/bin/env python3
"""Build the derived-data Kaggle packages from the repo checkout (no media, no scratch reads).

Usage: kaggle_derived.py REPO_DIR OUT_DIR
Writes:
  OUT_DIR/public/    candidate for public release: every tracked CSV/TSV/JSONL, rows kept only for
                     clips whose source allows sharing derived data (TalkVid incl. mirrors, NPTEL,
                     VoxBlink2 split A). Plus clips_manifest.csv and README.md.
  OUT_DIR/multitalk/ MultiTalk rows only. The MultiTalk agreement forbids publishing any portion of
                     the dataset or derived data: this package must stay private.
  OUT_DIR/report.csv one line per source file: rows kept, rows dropped by reason.
Dropped everywhere: VoxBlink2 split B and wave 2 (held out), VividHead, clips of unknown origin.
File paths are flattened (a/b/c.csv -> a__b__c.csv). HPC user names in paths are masked.
"""
import csv, io, os, re, subprocess, sys
from collections import Counter

csv.field_size_limit(1 << 30)
REPO, OUT = sys.argv[1], sys.argv[2]
HELD_PATH = re.compile(r"splitb|split_b|vb2b|vividhead|wave2|vb2w2|heldout|held_out|gold_key", re.I)
USER_PATH = re.compile(r"/(scratch|home)/[A-Za-z0-9._-]+")
UID_COLS = ("uid", "audio_uid", "uid_a", "uid_b")


def tracked():
    try:
        out = subprocess.check_output(["git", "-C", REPO, "ls-files"]).decode().splitlines()
    except Exception:  # not a git checkout: walk the tree
        out = [os.path.relpath(os.path.join(r, f), REPO) for r, ds, fs in os.walk(REPO)
               if "/.git" not in r for f in fs]
    return [f for f in out if re.search(r"\.(csv|tsv|jsonl)$", f) and not f.startswith("archive/")]


def vb2_splits():
    """VoxBlink2 speaker id -> "A", from split A manifests only (split B files are never opened)."""
    sp = {}
    p = os.path.join(REPO, "hpc_next/results_hpc/vb2_splitA_sample.csv")
    for r in csv.DictReader(open(p)):
        sp[r["youtube_id"]] = "A"
    p = os.path.join(REPO, "hpc_next/results_hpc/design_manifest_vb2_dev.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            sp[r["video_id"]] = "A"
    return sp


SPLIT = vb2_splits()
VB2 = re.compile(r"^vb2_[a-z]{2}_(id\d+)")


def source(uid):
    """-> (package, dataset) where package in public|multitalk|drop."""
    u = uid.strip().split("__")[0]  # en_00492__r076 -> en_00492
    if not u:
        return "drop", "empty"
    if u.startswith("mt_"):
        return "multitalk", "multitalk"
    m = VB2.match(u)
    if m:
        s = SPLIT.get(m.group(1))
        if s == "A":
            return "public", "voxblink2_A"
        return "drop", "voxblink2_not_split_A"
    if u.startswith("vb2"):
        return "drop", "voxblink2_other"
    if u.startswith("npt_"):
        return "public", "nptel"
    if re.match(r"^(en|ja|hi|zh|ko)_\d+$", u) or re.match(r"^y(en|ja|hi|zh|ko)_", u) \
            or re.match(r"^n[a-z]{2}_\d+$", u) or u.startswith(("idl_", "tl_", "video", "bench_")):
        return "public", "talkvid"
    return "drop", "unknown_origin"


def main():
    for d in ("public", "multitalk"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    rep = []
    for f in tracked():
        flat = f.replace("/", "__")
        if HELD_PATH.search(f):
            rep.append((f, "skipped_file_heldout", 0, 0, "")); continue
        raw = open(os.path.join(REPO, f), encoding="utf-8", errors="replace").read()
        raw = USER_PATH.sub(r"/\1/USER", raw)
        if f.endswith(".jsonl"):
            # JSONL logs carry no per-clip ids we can trust to filter: public only if no uid inside.
            if re.search(r'"(uid|clip_id)"', raw):
                rep.append((f, "skipped_jsonl_with_ids", 0, 0, "")); continue
            open(os.path.join(OUT, "public", flat), "w").write(raw)
            rep.append((f, "copied", raw.count("\n"), 0, "")); continue
        delim = "\t" if f.endswith(".tsv") else ","
        rows = list(csv.reader(io.StringIO(raw), delimiter=delim))
        if not rows:
            continue
        head, body = rows[0], rows[1:]
        idx = [head.index(c) for c in UID_COLS if c in head]
        if not idx:
            # Aggregate table (no clip ids): summary statistics, kept in the public package.
            open(os.path.join(OUT, "public", flat), "w").write(raw)
            rep.append((f, "aggregate", len(body), 0, "")); continue
        keep = {"public": [], "multitalk": []}; why = Counter()
        for r in body:
            pk = [source(r[i])[0] if i < len(r) else "drop" for i in idx]
            ds = [source(r[i])[1] if i < len(r) else "short_row" for i in idx]
            if all(p == "public" for p in pk):
                keep["public"].append(r)
            elif all(p in ("public", "multitalk") for p in pk) and "multitalk" in pk:
                keep["multitalk"].append(r)
            else:
                why.update(d for d, p in zip(ds, pk) if p == "drop")
        for p, rs in keep.items():
            if rs:
                with open(os.path.join(OUT, p, flat), "w", newline="") as fh:
                    w = csv.writer(fh, delimiter=delim); w.writerow(head); w.writerows(rs)
        rep.append((f, "filtered", len(keep["public"]), len(keep["multitalk"]),
                    ";".join(f"{k}={v}" for k, v in why.most_common())))
    with open(os.path.join(OUT, "report.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["file", "action", "rows_public", "rows_multitalk", "dropped"])
        w.writerows(rep)
    manifest()
    readme()


README_PUBLIC = """# indicsync derived data (lip-sync judge audit)

Per-clip lip-sync judge scores, features, labels and summary tables from the indic-talk project
(lip-sync judges such as SyncNet, StableSyncNet and Synchformer scored on multilingual talking-head clips).
No video, audio, frames or model weights are included.

## Contents
- `clips_manifest.csv`: one row per clip: uid, source dataset, language, speaker id, YouTube id or source
  URL, segment start and end (seconds). Use it to fetch the clips yourself from the original sources.
- Every other file is a results table from the project repository. The file name is the repository path
  with `/` replaced by `__`. Tables with a `uid` column keep only the clips listed under Sources.
- Results are development (exploratory) numbers unless the project paper says otherwise.

## Sources and licences
- TalkVid and TalkVid-Bench (FreedomIntelligence/TalkVid, CC BY-NC 4.0), including the ID-LoRA-TalkVid and
  TornadoLabs mirrors of TalkVid clips.
- VoxBlink2 split A speakers (Lin et al., Interspeech 2024, CC BY-NC-SA 4.0).
- NPTEL lectures (CC BY-NC-SA).
Because VoxBlink2 is share-alike, this package is released under CC BY-NC-SA 4.0: non-commercial use only,
credit the sources above, share derivatives under the same licence. The underlying videos belong to their
YouTube creators and are not redistributed here.

## Left out on purpose
- MultiTalk clips: its agreement forbids publishing any portion of the dataset or derived data.
- VoxBlink2 split B and later collection waves (held out for the confirmatory test), VividHead.
- Clips whose source could not be established.
"""


def readme():
    open(os.path.join(OUT, "public", "README.md"), "w").write(README_PUBLIC)
    open(os.path.join(OUT, "multitalk", "README.md"), "w").write(
        "# indicsync MultiTalk-derived scores (PRIVATE, do not publish)\n\n"
        "Rows for MultiTalk clips (mt_ uids) from the project results tables. The MultiTalk agreement "
        "(github.com/postech-ami/MultiTalk) allows non-commercial research use and internal copies only; it "
        "forbids publishing any portion of the dataset or derived data. Keep this dataset private and share "
        "it only with collaborators in the same organisation.\n")


def manifest():
    """One row per public clip: uid, dataset, lang, speaker, YouTube id or URL, segment."""
    seen = {}
    srcs = ["hpc_next/results_hpc/design_manifest.csv", "hpc_next/results_hpc/yield_sample.csv",
            "hpc_next/results_hpc/lang_sample.csv", "hpc_next/results_hpc/vb2_splitA_sample.csv",
            "fix/manifest_train.csv", "fix/manifest_train2.csv",
            "fix/manifest.csv", "team_per_clip.csv", "replication/mt_sample.csv"]
    for f in srcs:
        p = os.path.join(REPO, f)
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p, encoding="utf-8", errors="replace")):
            u = r.get("uid", "")
            pk, ds = source(u)
            if pk != "public" or u in seen:
                continue
            seen[u] = dict(uid=u, dataset=ds, lang=r.get("lang") or r.get("group") or "",
                           speaker_id=r.get("speaker_id") or r.get("speaker") or r.get("spk") or "",
                           youtube_id=r.get("youtube_id") or r.get("video_id") or r.get("yt") or "",
                           url=r.get("url") or "",
                           start=r.get("seg_start") or r.get("start") or "",
                           end=r.get("seg_end") or r.get("end") or "", manifest=f)
    with open(os.path.join(OUT, "public", "clips_manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["uid", "dataset", "lang", "speaker_id", "youtube_id", "url",
                                           "start", "end", "manifest"])
        w.writeheader(); w.writerows(seen.values())


if __name__ == "__main__":
    main()

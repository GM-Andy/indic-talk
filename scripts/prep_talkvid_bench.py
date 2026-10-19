"""Download the TalkVid-Bench language split (195 clips, 15 languages; CC BY-NC 4.0) and write a manifest.

Uses the muxed videos (`videos_w_audios`) so audio and video come from one file and cannot drift.
Video files stay outside the repo (pass --dest on scratch); only the manifest is small.
"""

import argparse
import concurrent.futures as cf
import csv
import json
import os
import re
import urllib.request

REPO = "FreedomIntelligence/TalkVid"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
SPLIT = "TalkVid-bench/language/videos_w_audios"


def ls(path):
    return json.load(urllib.request.urlopen(API + path))


def youtube_id(name):
    m = re.match(r"video(?:video)?(?:\d+_)?(.{11})-scene", name)
    return m.group(1) if m else name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dest", required=True)
    p.add_argument("--manifest", required=True)
    args = p.parse_args()
    os.makedirs(args.dest, exist_ok=True)

    rows, jobs = [], []
    for lang in [x["path"].split("/")[-1] for x in ls(SPLIT)]:
        for f in ls(f"{SPLIT}/{lang}"):
            name = f["path"].split("/")[-1]
            dst = os.path.join(args.dest, lang, name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            jobs.append((RAW + f["path"], dst))
            rows.append({"clip_id": name[:-4], "language": lang, "video": os.path.abspath(dst),
                         "speaker": youtube_id(name), "source": "talkvid_bench"})

    def get(job):
        url, dst = job
        for _ in range(3):
            try:
                if not os.path.exists(dst):
                    urllib.request.urlretrieve(url, dst + ".part")
                    os.replace(dst + ".part", dst)
                return None
            except Exception as e:  # retry flaky connections
                err = e
        return f"{url}: {err}"

    with cf.ThreadPoolExecutor(8) as ex:
        errors = [e for e in ex.map(get, jobs) if e]
    for e in errors:
        print("failed", e)
    ok = [r for r in rows if os.path.exists(r["video"])]
    with open(args.manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ok[0]))
        w.writeheader()
        w.writerows(ok)
    print(f"{len(ok)} clips written to {args.manifest}")


if __name__ == "__main__":
    main()

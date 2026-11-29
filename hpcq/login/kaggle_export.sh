#!/bin/bash
# Login node (has internet): publish the inputs that Kaggle and Colab runs need as PRIVATE Kaggle
# datasets on Tanmay's account, so backlog tasks can run there with identical inputs and weights.
# Datasets (all private):
#   <user>/indicsync-versions : versions/<uid>/{r100,r076,r132}.{mp4,wav} for judge_sample.csv
#   <user>/indicsync-langclips: lang_clips/*.mp4 (new-language arm, PREREG_LANGS)
#   <user>/indicsync-judgesw  : judge repos and weights from $WORK/software, large unused files cut
# Only derived manifests (sizes, sha256, pip freeze, git revs) go to HPCQ_OUT; no media.
# Needs a Kaggle token on the HPC, put there by the owner (home is over quota, so on scratch):
# $KAGGLE_CONFIG_DIR/access_token or kaggle.json, default /scratch/tanmay.mohan.ug24/.kaggle,
# chmod 600. Falls back to ~/.kaggle. This script never prints it.
# Env: WORK, WHAT (versions,langclips,judgesw,bkversions,courseemb,designlabels,inventory,derived,gold,index,rawclips,all; BKV picks bk versions), KUSER (iztanmaymohan), VERS (r100,r076,r132).
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
OUT=${HPCQ_OUT:-$WORK/kaggle_export_out}; mkdir -p "$OUT"
KUSER=${KUSER:-iztanmaymohan} WHAT=${WHAT:-versions,langclips,judgesw} VERS=${VERS:-r100,r076,r132}
STAGE=$WORK/kaggle_stage; mkdir -p "$STAGE" "$WORK/cache/pip"
PY=${PY:-$WORK/envs/indicsync2/bin/python}
export PIP_CACHE_DIR=$WORK/cache/pip PATH=$WORK/bin:$PATH
export KAGGLE_CONFIG_DIR=${KAGGLE_CONFIG_DIR:-/scratch/tanmay.mohan.ug24/.kaggle}
has_tok() { [ -s "$1/access_token" ] || [ -s "$1/kaggle.json" ]; }
has_tok "$KAGGLE_CONFIG_DIR" || { has_tok "$HOME/.kaggle" && export KAGGLE_CONFIG_DIR=$HOME/.kaggle; }
has_tok "$KAGGLE_CONFIG_DIR" || { echo "NO KAGGLE TOKEN in $KAGGLE_CONFIG_DIR or ~/.kaggle" >&2; exit 3; }
# Newer CLIs read KAGGLE_API_TOKEN; export it from the file without echoing it.
[ -s "$KAGGLE_CONFIG_DIR/access_token" ] && export KAGGLE_API_TOKEN="$(tr -d ' \n\r' < "$KAGGLE_CONFIG_DIR/access_token")"
# Kaggle access tokens need kaggle >= 1.8, which needs python >= 3.11 (the venv is 3.10 and the
# login python3 older): a separate uv venv on scratch (home is over quota, so caches too).
export UV_CACHE_DIR=$WORK/cache/uv UV_PYTHON_INSTALL_DIR=$WORK/software/uv_python
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$WORK/bin UV_NO_MODIFY_PATH=1 sh >/dev/null || exit 4; }
KV=$WORK/envs/kaggle_cli
[ -x "$KV/bin/python" ] || uv venv -q --python 3.12 "$KV" || exit 4
"$KV/bin/python" -c "import six, kaggle.cli" 2>/dev/null || uv pip install -q --python "$KV/bin/python" kaggle six || exit 4  # kaggle 2.x imports six without declaring it
kg() { "$KV/bin/kaggle" "$@"; }
kg --version || exit 4

publish() {  # dir slug title [licence]; always private, the owner flips visibility on kaggle.com
  local d=$1 slug=$2 title=$3 lic=${4:-other}
  printf '{"title":"%s","id":"%s/%s","licenses":[{"name":"%s"}],"isPrivate":true}\n' \
    "$title" "$KUSER" "$slug" "$lic" > "$d/dataset-metadata.json"
  if kg datasets status "$KUSER/$slug" >/dev/null 2>&1; then
    kg datasets version -p "$d" -m "hpc export $(date -u +%FT%TZ)" --dir-mode tar -q
  else
    kg datasets create -p "$d" --dir-mode tar -q
  fi
  local rc=$?; echo "published $KUSER/$slug rc=$rc"; return $rc
}

# Provenance: environment and repo revisions, for pinning the same versions off-cluster.
"$PY" -m pip freeze > "$OUT/pip_freeze_indicsync2.txt" 2>/dev/null
"$PY" -c "import torch,sys;print(sys.version);print('torch',torch.__version__,'cuda',torch.version.cuda)" > "$OUT/python_torch.txt" 2>&1
for r in syncnet_python LatentSync Synchformer; do
  printf '%s %s\n' "$r" "$(git -C "$WORK/software/$r" rev-parse HEAD 2>/dev/null || echo no-git)"
done > "$OUT/software_revs.txt"
ffmpeg -version | head -1 > "$OUT/ffmpeg_version.txt"

if [[ ,$WHAT, == *,versions,* ]]; then
  D=$STAGE/versions; rm -rf "$D"; mkdir -p "$D/versions"
  "$PY" - "$CODE/hpc_next/results_hpc/judge_sample.csv" "$WORK/versions" "$D/versions" "$VERS" > "$OUT/versions_manifest.csv" <<'PY'
import csv, hashlib, os, sys
src, dst, vers = sys.argv[2], sys.argv[3], sys.argv[4].split(",")
print("uid,version,ext,bytes,sha256")
for r in csv.DictReader(open(sys.argv[1])):
    for v in vers:
        for ext in ("mp4", "wav"):
            p = os.path.join(src, r["uid"], f"{v}.{ext}")
            if not os.path.exists(p):
                print(f"{r['uid']},{v},{ext},0,missing"); continue
            os.makedirs(os.path.join(dst, r["uid"]), exist_ok=True)
            q = os.path.join(dst, r["uid"], f"{v}.{ext}")
            if not os.path.exists(q): os.symlink(os.path.realpath(p), q)
            print(f"{r['uid']},{v},{ext},{os.path.getsize(p)},{hashlib.sha256(open(p,'rb').read()).hexdigest()}")
PY
  # Kaggle's uploader does not follow symlinks reliably: materialise as one tar per run.
  tar -C "$D" -chf "$D/versions.tar" versions && rm -rf "$D/versions"
  du -sh "$D" | tee -a "$OUT/sizes.txt"
  publish "$D" indicsync-versions "indicsync versions"
fi

if [[ ,$WHAT, == *,langclips,* ]]; then
  D=$STAGE/langclips; rm -rf "$D"; mkdir -p "$D"
  ls "$WORK"/lang_clips/*.mp4 2>/dev/null | wc -l > "$OUT/langclips_count.txt"
  tar -C "$WORK" -chf "$D/lang_clips.tar" --exclude=DONE lang_clips
  ( cd "$WORK/lang_clips" && sha256sum *.mp4 ) > "$OUT/langclips_sha256.txt" 2>/dev/null
  du -sh "$D" | tee -a "$OUT/sizes.txt"
  publish "$D" indicsync-langclips "indicsync langclips"
fi

if [[ ,$WHAT, == *,judgesw,* ]]; then
  D=$STAGE/judgesw; rm -rf "$D"; mkdir -p "$D"
  SY=${SY_CKPT:-23-12-23T18-33-57}
  # Code of the three judge repos plus only the weights the judges load (no generator UNet).
  tar -C "$WORK/software" -chf "$D/software.tar" \
    --exclude=.git --exclude='*.mp4' --exclude='LatentSync/checkpoints/*' --exclude='Synchformer/logs/*' \
    syncnet_python LatentSync Synchformer
  tar -C "$WORK/software" -rhf "$D/software.tar" LatentSync/checkpoints/stable_syncnet.pt \
    "Synchformer/logs/sync_models/$SY"
  [ -d "$WORK/cache/torch" ] && tar -C "$WORK/cache" -chf "$D/torch_cache.tar" torch
  ( cd "$WORK/software" && sha256sum syncnet_python/data/syncnet_v2.model \
      syncnet_python/detectors/s3fd/weights/sfd_face.pth LatentSync/checkpoints/stable_syncnet.pt \
      "Synchformer/logs/sync_models/$SY/$SY.pt" ) > "$OUT/weights_sha256.txt" 2>&1
  tar -tvf "$D/software.tar" | sort -k3 -n -r | head -20 > "$OUT/software_tar_largest.txt"
  du -sh "$D" | tee -a "$OUT/sizes.txt"
  publish "$D" indicsync-judgesw "indicsync judgesw"
fi
if [[ ,$WHAT, == *,bkversions,* ]]; then
  # Materialised stream edits (29_materialise) for the extra-judge tasks; BKV lists versions.
  D=$STAGE/bkversions; rm -rf "$D"; mkdir -p "$D"
  BKV=${BKV:-v_res112,v_res112_swap,v_res56,v_res56_swap,v_blur2,v_blur2_swap,v_crf40,v_crf40_swap,v_fps12,v_fps12_swap,v_gray,v_gray_swap,v_flip,v_flip_swap,v_dark,v_dark_swap,v_jitter4,v_jitter4_swap,v_rgb,v_rgb_swap}
  ( cd "$WORK" && for v in ${BKV//,/ }; do ls bk_versions/*/"$v".mp4 bk_versions/*/"$v".wav 2>/dev/null; done ) > "$D/list.txt"
  wc -l < "$D/list.txt" > "$OUT/bkversions_count.txt"
  tar -C "$WORK" -chf "$D/bk_versions.tar" -T "$D/list.txt" && rm "$D/list.txt"
  du -sh "$D" | tee -a "$OUT/sizes.txt"
  publish "$D" indicsync-bkversions "indicsync bkversions"
fi
if [[ ,$WHAT, == *,courseemb,* ]]; then
  # Course arm (research/course/PREREG_COURSE.md): per-window SyncNet embeddings only (no media):
  # course/eval/emb (577 study clips: v, a, a_swap, v_gain0.5, v_gain2) and fix/train_feats (English
  # training clips, pretrained SyncNet, with extract logs).
  D=$STAGE/courseemb; rm -rf "$D"; mkdir -p "$D"
  ( cd "$WORK" && ls course/eval/emb/*/*.npz course/sample_used.csv fix/train_feats/*.npz fix/train_feats/extract_log_*.csv 2>/dev/null ) > "$D/list.txt"
  wc -l < "$D/list.txt" > "$OUT/courseemb_count.txt"
  tar -C "$WORK" -chf "$D/course_emb.tar" -T "$D/list.txt" && rm "$D/list.txt"
  du -sh "$D" | tee -a "$OUT/sizes.txt"
  publish "$D" indicsync-course-emb "indicsync course emb"
fi
if [[ ,$WHAT, == *,designlabels,* ]]; then
  # Blind human frame-step check (research/backlog/DESIGN.md section A): 200 design clips muxed to <blind id>.mp4
  # with sound, plus the sheet and instructions. The blind-id key is NOT included.
  D=$STAGE/designlabels; rm -rf "$D"; mkdir -p "$D/clips"
  KEY=$CODE/research/backlog/label_check_key/label_key.csv; VD=${VERSIONS_DIR:-$WORK/design_versions}
  n=0; while IFS=, read -r blind uid ds lg; do
    [ "$blind" = blind ] && continue
    ffmpeg -loglevel error -y -i "$VD/$uid/r100.mp4" -i "$VD/$uid/r100.wav" -c:v copy -c:a aac -shortest "$D/clips/$blind.mp4" && n=$((n+1))
  done < "$KEY"
  echo "$n label clips" | tee "$OUT/designlabels_count.txt"
  cp "$CODE/research/backlog/label_check/label_sheet.csv" "$CODE/research/backlog/label_check/INSTRUCTIONS.md" "$D/"
  tar -C "$D" -chf "$D/clips.tar" clips && rm -rf "$D/clips"
  du -sh "$D" | tee -a "$OUT/sizes.txt"
  publish "$D" indicsync-labelcheck "indicsync labelcheck"
fi
if [[ ,$WHAT, == *,inventory,* ]]; then
  # Sizes and clip counts of the scratch data dirs (read only), to plan media uploads. No file names.
  { echo "## du $WORK"; timeout 1500 du -h --max-depth=1 "$WORK" 2>/dev/null | sort -h
    R=/scratch/rohan.gupta.ug24/indicsync_v2
    echo "## du $R"; timeout 900 du -h --max-depth=1 "$R" 2>/dev/null | sort -h
    echo "## mp4 counts"; for d in "$WORK"/* "$R"/*; do [ -d "$d" ] || continue
      n=$(timeout 120 find "$d" -name '*.mp4' 2>/dev/null | wc -l); [ "$n" -gt 0 ] && echo "$n $d"; done
  } > "$OUT/inventory.txt" 2>&1
fi
if [[ ,$WHAT, == *,derived,* ]]; then
  # Results tables from this checkout, filtered by source licence (hpcq/login/kaggle_derived.py).
  D=$STAGE/derived; rm -rf "$D"; mkdir -p "$D"
  for t in 1 2 3; do rm -rf "$D"; mkdir -p "$D"; "$PY" "$CODE/hpcq/login/kaggle_derived.py" "$CODE" "$D" && break
    [ $t = 3 ] && exit 5; sleep 30; done  # scratch gave a transient EFAULT once (kaggle-export-all-2)
  cp "$D/report.csv" "$OUT/derived_report.csv"
  du -sh "$D/public" "$D/multitalk" | tee -a "$OUT/sizes.txt"
  if ! publish "$D/public" indicsync-derived "indicsync derived scores and labels" CC-BY-NC-SA-4.0; then
    # Retry with the tables in one subfolder (uploaded as a single archive), README and manifest on top.
    mkdir -p "$D/public/tables"; find "$D/public" -maxdepth 1 -type f \( -name '*.csv' -o -name '*.tsv' -o -name '*.jsonl' \) \
      ! -name clips_manifest.csv -exec mv {} "$D/public/tables/" \;
    sleep 60; publish "$D/public" indicsync-derived "indicsync derived scores and labels" CC-BY-NC-SA-4.0
  fi
  publish "$D/multitalk" indicsync-derived-multitalk "indicsync multitalk scores private"
fi
if [[ ,$WHAT, == *,gold,* ]]; then
  # Gold set v1 labelling bundle (frame strips + spectrograms). The answer key gold_key.csv stays on scratch.
  D=$STAGE/gold; rm -rf "$D"; mkdir -p "$D"; G=$WORK/gold_v1/gold_bundle_v1.tar
  [ -s "$G" ] || { echo "no gold bundle at $G" >&2; exit 6; }
  ln "$G" "$D/" 2>/dev/null || cp "$G" "$D/"
  tar -tf "$D/gold_bundle_v1.tar" | grep -c . > "$OUT/gold_members.txt"
  if tar -tf "$D/gold_bundle_v1.tar" | grep -q 'gold_key\.csv$'; then echo "gold_key.csv inside the bundle: not publishing" >&2; exit 7; fi
  du -sh "$D" | tee -a "$OUT/sizes.txt"
  publish "$D" indicsync-gold-v1 "indicsync gold set v1 bundle"
fi
if [[ ,$WHAT, == *,rawclips,* ]]; then
  # Source clips, PRIVATE ONLY (YouTube creators' copyright). One dataset per licence family.
  # VoxBlink2: only uids in the split A sample (split B and wave 2 are held out and never listed).
  R=/scratch/rohan.gupta.ug24/indicsync_v2
  D=$STAGE/rawtv; rm -rf "$D"; mkdir -p "$D"
  ( cd "$R" && ls clips/*.mp4 ) > "$D/l1.txt"; ( cd "$WORK" && find yield_clips -type f \( -name '*.mp4' -o -name '*.wav' \) ) > "$D/l2.txt"
  tar -C "$R" -chf "$D/talkvid_clips.tar" -T "$D/l1.txt"; tar -C "$WORK" -chf "$D/talkvid_yield_clips.tar" -T "$D/l2.txt"
  cat "$D/l1.txt" "$D/l2.txt" | wc -l > "$OUT/rawtv_count.txt"; rm "$D"/l?.txt
  du -sh "$D" | tee -a "$OUT/sizes.txt"; publish "$D" indicsync-talkvid-clips "indicsync talkvid clips private"
  D=$STAGE/rawvb2; rm -rf "$D"; mkdir -p "$D"
  cut -d, -f1 "$CODE/hpc_next/results_hpc/vb2_splitA_sample.csv" | tail -n +2 > "$D/uids.txt"
  ( cd "$WORK" && find vb2 -type f \( -name '*.mp4' -o -name '*.wav' \) | grep -F -f "$D/uids.txt" ) > "$D/list.txt"
  wc -l < "$D/list.txt" > "$OUT/rawvb2_count.txt"
  [ -s "$D/list.txt" ] && tar -C "$WORK" -chf "$D/vb2_splitA_clips.tar" -T "$D/list.txt"; rm "$D/uids.txt" "$D/list.txt"
  du -sh "$D" | tee -a "$OUT/sizes.txt"; [ -s "$D/vb2_splitA_clips.tar" ] && publish "$D" indicsync-vb2a-clips "indicsync voxblink2 split A clips private"
  D=$STAGE/rawdesign; rm -rf "$D"; mkdir -p "$D"
  tar -C "$WORK" -chf "$D/design_versions_v2.tar" design_versions_v2
  du -sh "$D" | tee -a "$OUT/sizes.txt"; publish "$D" indicsync-design-v2 "indicsync design versions v2 private"
  D=$STAGE/rawmt; rm -rf "$D"; mkdir -p "$D"
  tar -C "$R" -chf "$D/multitalk_train.tar" mt_train
  du -sh "$D" | tee -a "$OUT/sizes.txt"; publish "$D" indicsync-multitalk-clips "indicsync multitalk clips private"
fi
if [[ ,$WHAT, == *,index,* ]]; then
  # One private entry point: README that describes every indicsync dataset and links to them.
  D=$STAGE/index; rm -rf "$D"; mkdir -p "$D"; cp "$CODE/hpcq/login/kaggle_index_README.md" "$D/README.md"
  publish "$D" indicsync-index "indicsync index and README"
fi
if [[ ,$WHAT, == *,all,* ]]; then
  # One private dataset with everything, so the owner shares a single link. Hard links (same filesystem),
  # one folder per part. Needs the per-part stage dirs from earlier exports. Includes MultiTalk parts:
  # share with the research team only, never publish.
  D=$STAGE/all; rm -rf "$D"; mkdir -p "$D"
  for part in derived/public:tables_derived derived/multitalk:tables_multitalk courseemb:course_embeddings gold:gold_set_v1 \
              rawtv:clips_talkvid rawvb2:clips_voxblink2_splitA rawdesign:clips_design_v2 rawmt:clips_multitalk \
              versions:clips_speed_versions langclips:clips_new_language designlabels:clips_label_check judgesw:judge_code_weights; do
    src=$STAGE/${part%%:*}; dst=$D/${part##*:}
    if [ -d "$src" ]; then cp -al "$src" "$dst" && rm -f "$dst/dataset-metadata.json" && echo "part ${part##*:} ok" >> "$OUT/all_parts.txt"
    else echo "part ${part##*:} MISSING $src" >> "$OUT/all_parts.txt"; fi
  done
  cp "$CODE/hpcq/login/kaggle_index_README.md" "$D/README.md"
  du -sh "$D" | tee -a "$OUT/sizes.txt"
  publish "$D" indicsync-all "indicsync all data private"
fi
echo "export done"

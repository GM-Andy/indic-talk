#!/usr/bin/env bash
# GitHub-mailbox runner for the Plaksha HPC.
#
# Every few minutes (cron or scrontab) this script:
#   1. pulls the code branch, where Claude pushes job files to jobs/queue/<id>.sbatch
#   2. checks each new job against the policy in ~/.lipaudit/runner.conf
#   3. submits it with sbatch from a pinned git worktree (the code cannot change under a running job)
#   4. tracks state with sacct, copies small result files into the results branch and pushes them
#
# Nothing here reads or prints credentials. Git push uses whatever credential helper the owner set up.
# Kill switch: create ~/.lipaudit/STOP (owner) or jobs/STOP in the repo (Claude). The runner then only
# reports state and submits nothing.

set -uo pipefail

CONF="${LIPAUDIT_CONF:-$HOME/.lipaudit/runner.conf}"
[[ -f "$CONF" ]] || { echo "missing $CONF (copy hpc/runner.conf.example)"; exit 1; }
# shellcheck source=/dev/null
source "$CONF"

: "${REPO_URL:?}" "${CODE_BRANCH:?}" "${RESULTS_BRANCH:=hpc-results}" "${STATE_DIR:=$HOME/.lipaudit}"
: "${WORK_DIR:?}" "${MAX_ACTIVE:=4}" "${MAX_HOURS_RTX:=24}" "${MAX_HOURS_H200:=48}" "${MAX_GPUS:=1}"
: "${RTX_GRES:=gpu:1}" "${H200_GRES:=gpu:1}" "${GPU_PARTITION:=}" "${H200_PARTITION:=$GPU_PARTITION}"
: "${CPU_PARTITION:=}" "${MAX_RESULT_KB:=2048}" "${MAX_HOURS_LOGIN:=4}" "${SLURM_ACCOUNT:=}" "${SLURM_QOS:=}" "${ENV_SNIPPET:=$STATE_DIR/env.sh}"

CODE="$STATE_DIR/code"        # clone that tracks CODE_BRANCH
RESULTS="$STATE_DIR/results"  # worktree on RESULTS_BRANCH
JOBS="$STATE_DIR/jobs"        # one pinned worktree per job
LOG="$STATE_DIR/runner.log"
mkdir -p "$STATE_DIR" "$JOBS" "$WORK_DIR"

log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

exec 9>"$STATE_DIR/runner.lock"
flock -n 9 || exit 0  # previous run still going

# ---------- git setup ----------
if [[ ! -d "$CODE/.git" ]]; then
  git clone -q --branch "$CODE_BRANCH" "$REPO_URL" "$CODE" || { log "clone failed"; exit 1; }
fi
git -C "$CODE" fetch -q origin "$CODE_BRANCH" || { log "fetch failed"; exit 1; }
git -C "$CODE" checkout -q -B "$CODE_BRANCH" "origin/$CODE_BRANCH"
HEAD_SHA=$(git -C "$CODE" rev-parse HEAD)

if [[ ! -d "$RESULTS" ]]; then
  if git -C "$CODE" ls-remote --exit-code --heads origin "$RESULTS_BRANCH" >/dev/null; then
    git -C "$CODE" fetch -q origin "$RESULTS_BRANCH"
    git -C "$CODE" worktree add -q -B "$RESULTS_BRANCH" "$RESULTS" "origin/$RESULTS_BRANCH"
  else
    git -C "$CODE" worktree add -q --detach "$RESULTS"
    git -C "$RESULTS" checkout -q --orphan "$RESULTS_BRANCH"
    git -C "$RESULTS" rm -rq --cached . 2>/dev/null; find "$RESULTS" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
    echo "# HPC results (written by hpc/runner.sh)" > "$RESULTS/README.md"
    git -C "$RESULTS" add README.md && git -C "$RESULTS" -c user.name=lipaudit-runner -c user.email=runner@localhost commit -qm "Start results branch"
  fi
fi
git -C "$RESULTS" pull -q --rebase origin "$RESULTS_BRANCH" 2>/dev/null
mkdir -p "$RESULTS/status" "$RESULTS/results"

# ---------- helpers ----------
directive() {  # value of "#SBATCH --name=value" or "#SBATCH --name value"
  sed -nE "s/^#SBATCH[[:space:]]+--$2(=|[[:space:]]+)([^[:space:]]+).*/\2/p" "$1" | tail -1
}

hours_of() {  # SLURM --time to whole hours, rounded up. Forms: M, M:S, H:M:S, D-H, D-H:M, D-H:M:S
  local t="$1" d=0 h=0 m=0 s=0 a b c
  if [[ "$t" == *-* ]]; then
    d="${t%%-*}"; IFS=: read -r a b c <<< "${t#*-}"; h=${a:-0}; m=${b:-0}; s=${c:-0}
  else
    IFS=: read -r a b c <<< "$t"
    if [[ -n "$c" ]]; then h=$a; m=$b; s=$c; else m=${a:-0}; s=${b:-0}; fi
  fi
  echo $(( (10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s + 3599) / 3600 ))
}

json_status() {  # id state slurm_id reason
  printf '{"id":"%s","state":"%s","slurm_id":"%s","commit":"%s","reason":"%s","updated":"%s"}\n' \
    "$1" "$2" "$3" "$4" "$5" "$(date -u +%FT%TZ)" > "$RESULTS/status/$1.json"
}

field() { sed -nE "s/.*\"$2\":\"([^\"]*)\".*/\1/p" "$1"; }

kind_of() { sed -nE 's/^# lipaudit: kind=([a-z0-9_]+).*/\1/p' "$1" | head -1; }

deps_state() {  # ready | wait | blocked, from "# lipaudit: after=id1,id2"
  local deps d st
  deps=$(sed -nE 's/^# lipaudit: after=([a-z0-9_,-]+).*/\1/p' "$1" | head -1)
  for d in ${deps//,/ }; do
    [[ -f "$RESULTS/status/$d.json" ]] || { echo wait; return; }
    st=$(field "$RESULTS/status/$d.json" state)
    case "$st" in
      COMPLETED) ;;
      PENDING|RUNNING|SUBMITTED|REQUEUED|CONFIGURING|COMPLETING|PREEMPTED|REQUEUE_HOLD|RESIZING|SUSPENDED) echo wait; return ;;
      *) echo blocked; return ;;
    esac
  done
  echo ready
}

push_results() {
  git -C "$RESULTS" add -A status results
  git -C "$RESULTS" diff --cached --quiet && return 0
  git -C "$RESULTS" -c user.name="lipaudit-runner" -c user.email="runner@localhost" commit -qm "runner: $(date -u +%FT%TZ)"
  for i in 1 2 3; do
    git -C "$RESULTS" push -q origin "$RESULTS_BRANCH" && return 0
    git -C "$RESULTS" pull -q --rebase origin "$RESULTS_BRANCH"; sleep $((i * 5))
  done
}

validate() {  # prints a reason and returns 1 if the job breaks policy
  local f="$1" gres time part gpus hours kind
  kind=$(sed -nE 's/^# lipaudit: kind=([a-z0-9_]+).*/\1/p' "$f" | head -1)
  [[ "$kind" =~ ^(login|cpu|rtx|h200_training)$ ]] || { echo "missing '# lipaudit: kind=login|cpu|rtx|h200_training'"; return 1; }
  grep -qE '^#SBATCH[[:space:]]+--(wrap|uid|gid|exclusive)' "$f" && { echo "forbidden sbatch option"; return 1; }
  # account and QoS come only from runner.conf, so a job file cannot pick a higher tier
  grep -qE '^#SBATCH[[:space:]]+(--account|--qos|-A|-q)([=[:space:]]|$)' "$f" && { echo "jobs must not set --account or --qos"; return 1; }
  time=$(directive "$f" time); [[ -n "$time" ]] || { echo "no --time"; return 1; }
  hours=$(hours_of "$time")
  gres=$(directive "$f" gres)
  gpus=$(sed -nE 's/.*:([0-9]+)$/\1/p' <<< "$gres"); gpus=${gpus:-0}
  case "$kind" in
    login) [[ -z "$gres" ]] || { echo "login job asks for a GPU"; return 1; }
          (( hours <= MAX_HOURS_LOGIN )) || { echo "login job over $MAX_HOURS_LOGIN h"; return 1; } ;;
    cpu)  [[ -z "$gres" ]] || { echo "cpu job asks for a GPU"; return 1; }
          (( hours <= MAX_HOURS_RTX )) || { echo "time over cap"; return 1; } ;;
    rtx)  [[ "$gres" == "@RTX_GRES@" || "$gres" == "$RTX_GRES" ]] || { echo "rtx job must use @RTX_GRES@"; return 1; }
          (( hours <= MAX_HOURS_RTX )) || { echo "time over RTX cap ($MAX_HOURS_RTX h)"; return 1; } ;;
    h200_training)
          [[ "$gres" == "@H200_GRES@" || "$gres" == "$H200_GRES" ]] || { echo "H200 job must use @H200_GRES@"; return 1; }
          (( hours <= MAX_HOURS_H200 )) || { echo "time over H200 cap ($MAX_HOURS_H200 h)"; return 1; } ;;
  esac
  (( gpus <= MAX_GPUS )) || { echo "more than $MAX_GPUS GPUs"; return 1; }
  return 0
}

render() {  # fill placeholders; jobs never contain cluster-specific names
  local f="$1" id="$2" wt="$3"
  sed -e "s|@RTX_GRES@|$RTX_GRES|g" -e "s|@H200_GRES@|$H200_GRES|g" \
      -e "s|@GPU_PARTITION@|$GPU_PARTITION|g" -e "s|@H200_PARTITION@|$H200_PARTITION|g" \
      -e "s|@CPU_PARTITION@|$CPU_PARTITION|g" -e "s|@CODE@|$wt|g" -e "s|@WORK@|$WORK_DIR|g" \
      -e "s|@RUN@|$WORK_DIR/runs/$id|g" -e "s|@ENV@|$ENV_SNIPPET|g" -e "s|@JOB_ID@|$id|g" "$f" \
  | sed -E '/^#SBATCH[[:space:]]+--partition(=|[[:space:]]+)$/d'  # drop empty partition lines
}

collect() {  # copy small text results; never videos, arrays or anything over the size cap
  local id="$1" src="$WORK_DIR/runs/$1" dst="$RESULTS/results/$1"
  mkdir -p "$dst"
  [[ -d "$src" ]] || return 0
  find "$src" -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.csv' -o -name '*.md' \
       -o -name '*.txt' -o -name '*.out' -o -name '*.err' -o -name '*.png' -o -name '*.svg' \) \
       -size -"${MAX_RESULT_KB}"k -not -path '*/emb/*' -print0 |
  while IFS= read -r -d '' f; do
    rel="${f#"$src"/}"; mkdir -p "$dst/$(dirname "$rel")"
    # redact anything that looks like a token before it can reach GitHub
    sed -E 's/(ghp_|github_pat_|hf_|gho_|ghs_)[A-Za-z0-9_]{10,}/[REDACTED]/g' "$f" > "$dst/$rel" 2>/dev/null || cp "$f" "$dst/$rel"
  done
}

# ---------- 1. update states of submitted jobs ----------
active=0
for s in "$RESULTS"/status/*.json; do
  [[ -f "$s" ]] || continue
  st=$(field "$s" state); id=$(field "$s" id); sid=$(field "$s" slurm_id); sha=$(field "$s" commit)
  [[ "$st" =~ ^(PENDING|RUNNING|SUBMITTED|REQUEUED|CONFIGURING|COMPLETING|PREEMPTED|REQUEUE_HOLD|RESIZING|SUSPENDED)$ ]] || continue
  if [[ "$sid" == login ]]; then  # we hold the lock, so a login job still marked RUNNING was interrupted
    collect "$id"; json_status "$id" "FAILED" "login" "$sha" "runner interrupted"; continue
  fi
  now=$(sacct -n -X -P -j "$sid" -o State 2>/dev/null | head -1 | awk '{print $1}')
  [[ -z "$now" ]] && now=$(squeue -h -j "$sid" -o %T 2>/dev/null)
  [[ -z "$now" ]] && now="UNKNOWN"
  # general-QoS jobs can be preempted and requeued by higher tiers; those states are still in flight
  if [[ "$now" =~ ^(PENDING|RUNNING|REQUEUED|CONFIGURING|COMPLETING|PREEMPTED|REQUEUE_HOLD|RESIZING|SUSPENDED)$ ]]; then
    active=$((active + 1)); json_status "$id" "$now" "$sid" "$sha" ""
    collect "$id"  # partial logs while running
  else
    collect "$id"; json_status "$id" "$now" "$sid" "$sha" ""
    git -C "$CODE" worktree remove --force "$JOBS/$id" 2>/dev/null
    log "job $id ($sid) finished: $now"
  fi
done

# ---------- 2. submit new jobs ----------
if [[ -e "$STATE_DIR/STOP" || -e "$CODE/jobs/STOP" ]]; then
  log "STOP present, not submitting"
else
  for f in "$CODE"/jobs/queue/*.sbatch; do
    [[ -f "$f" ]] || continue
    id=$(basename "$f" .sbatch)
    [[ "$id" =~ ^[a-z0-9][a-z0-9_-]{2,60}$ ]] || { log "bad job id $id"; continue; }
    [[ -f "$RESULTS/status/$id.json" ]] && continue  # each id runs once; use a new id to re-run
    (( active < MAX_ACTIVE )) || { log "MAX_ACTIVE reached"; break; }
    if ! reason=$(validate "$f"); then
      json_status "$id" "REJECTED" "" "$HEAD_SHA" "$reason"; log "rejected $id: $reason"; continue
    fi
    # A bare "gpu:1" could land on an H200; GPU jobs wait until runner.conf names the GPU type.
    case "$(kind_of "$f")" in
      rtx) [[ "$RTX_GRES" =~ ^gpu:[A-Za-z0-9_]+:[0-9]+$ ]] || { log "waiting: RTX_GRES has no GPU type ($id)"; continue; } ;;
      h200_training) [[ "$H200_GRES" =~ ^gpu:[A-Za-z0-9_]+:[0-9]+$ ]] || { log "waiting: H200_GRES has no GPU type ($id)"; continue; } ;;
    esac
    case "$(deps_state "$f")" in
      wait) continue ;;
      blocked) json_status "$id" "BLOCKED" "" "$HEAD_SHA" "a dependency did not complete"; continue ;;
    esac
    wt="$JOBS/$id"
    git -C "$CODE" worktree add -q --detach "$wt" "$HEAD_SHA" || { log "worktree failed $id"; continue; }
    mkdir -p "$WORK_DIR/runs/$id"
    render "$f" "$id" "$wt" > "$WORK_DIR/runs/$id/job.sbatch"
    if [[ "$(kind_of "$f")" == login ]]; then
      # Downloads and installs that need the login node's internet. Run in the foreground under a
      # timeout and low priority; the lock keeps later cron runs from overlapping while it works.
      run="$WORK_DIR/runs/$id"
      json_status "$id" "RUNNING" "login" "$HEAD_SHA" ""; push_results
      log "running login job $id"
      ( cd "$wt" && timeout "$(hours_of "$(directive "$f" time)")h" nice -n 10 bash "$run/job.sbatch" \
          > "$run/login.out" 2> "$run/login.err" )
      rc=$?
      [[ $rc == 0 ]] && st=COMPLETED || st=FAILED
      collect "$id"; json_status "$id" "$st" "login" "$HEAD_SHA" "exit $rc"; push_results
      git -C "$CODE" worktree remove --force "$wt" 2>/dev/null
      log "login job $id finished: $st (exit $rc)"
      continue
    fi
    if sid=$(cd "$wt" && sbatch --parsable --chdir="$wt" ${SLURM_ACCOUNT:+--account="$SLURM_ACCOUNT"} ${SLURM_QOS:+--qos="$SLURM_QOS"} \
             --output="$WORK_DIR/runs/$id/slurm-%j.out" --error="$WORK_DIR/runs/$id/slurm-%j.err" \
             "$WORK_DIR/runs/$id/job.sbatch" 2>"$WORK_DIR/runs/$id/sbatch.err"); then
      sid="${sid%%;*}"; json_status "$id" "SUBMITTED" "$sid" "$HEAD_SHA" ""; active=$((active + 1))
      log "submitted $id as $sid at $HEAD_SHA"
    else
      json_status "$id" "SUBMIT_FAILED" "" "$HEAD_SHA" "$(tr -d '"\n' < "$WORK_DIR/runs/$id/sbatch.err" | head -c 300)"
      collect "$id"; log "sbatch failed $id"
    fi
  done
fi

# ---------- 3. heartbeat and push ----------
# Commit when a job changed state or produced files; otherwise refresh the heartbeat at most hourly.
git -C "$RESULTS" add -A status results
changed=1; git -C "$RESULTS" diff --cached --quiet && changed=0
last=$(git -C "$RESULTS" log -1 --format=%ct 2>/dev/null || echo 0)
if (( changed == 1 || $(date +%s) - last > 3600 )); then
  {
    echo "updated: $(date -u +%FT%TZ)"
    echo "code_commit: $HEAD_SHA"
    echo "active_jobs: $active"
    echo "stop: $([[ -e "$STATE_DIR/STOP" || -e "$CODE/jobs/STOP" ]] && echo yes || echo no)"
    echo "queue:"; squeue -h -u "${USER:-$(id -un)}" -o "  %i %j %T %M %R" 2>/dev/null | head -20
  } > "$RESULTS/status/HEARTBEAT.txt"
  tail -n 200 "$LOG" | sed -E 's/(ghp_|github_pat_|hf_)[A-Za-z0-9_]{10,}/[REDACTED]/g' > "$RESULTS/status/runner_log_tail.txt"
  push_results
fi

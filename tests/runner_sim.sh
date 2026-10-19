#!/usr/bin/env bash
# Offline test of hpc/runner.sh: a local bare repo stands in for GitHub, and stub sbatch/sacct/squeue
# run each job immediately. Usage: bash tests/runner_sim.sh   (needs only git and bash)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
export HOME="$T/home"; mkdir -p "$HOME" "$T/bin" "$T/slurm"

# --- stub SLURM ---
cat > "$T/bin/sbatch" <<EOF
#!/usr/bin/env bash
script="\${@: -1}"; out=""; for a in "\$@"; do [[ "\$a" == --output=* ]] && out="\${a#--output=}"; done
id=\$(( \$(ls "$T/slurm" | wc -l) + 1000 ))
bash "\$script" > "\${out//%j/\$id}" 2>&1 && echo COMPLETED > "$T/slurm/\$id" || echo FAILED > "$T/slurm/\$id"
echo "\$id"
EOF
cat > "$T/bin/sacct" <<EOF
#!/usr/bin/env bash
for a in "\$@"; do [[ "\$prev" == -j ]] && id="\$a"; prev="\$a"; done; cat "$T/slurm/\$id" 2>/dev/null
EOF
printf '#!/usr/bin/env bash\nexit 0\n' > "$T/bin/squeue"
chmod +x "$T/bin/"*; export PATH="$T/bin:$PATH"

# --- fake GitHub ---
git init -q --bare "$T/origin.git"
git clone -q "$T/origin.git" "$T/dev"
cd "$T/dev"; git checkout -q -b work
git config user.email t@t; git config user.name t
mkdir -p jobs/queue
cat > jobs/queue/j001-ok.sbatch <<'EOF'
#!/bin/bash
# lipaudit: kind=rtx
#SBATCH --gres=@RTX_GRES@
#SBATCH --time=00:10:00
mkdir -p @RUN@ && echo "hello from @JOB_ID@" > @RUN@/result.txt && echo '{"x":1}' > @RUN@/m.json
echo "token ghp_abcdefghijklmnop0123" > @RUN@/leak.txt
EOF
cat > jobs/queue/j002-after.sbatch <<'EOF'
#!/bin/bash
# lipaudit: kind=cpu
# lipaudit: after=j001-ok
#SBATCH --time=5
mkdir -p @RUN@ && echo done > @RUN@/after.txt
EOF
cat > jobs/queue/j003-h200-bad.sbatch <<'EOF'
#!/bin/bash
# lipaudit: kind=rtx
#SBATCH --gres=gpu:h200:2
#SBATCH --time=1-00:00:00
echo should not run
EOF
cat > jobs/queue/j005-qos.sbatch <<'EOF'
#!/bin/bash
# lipaudit: kind=rtx
#SBATCH --gres=@RTX_GRES@
#SBATCH --qos=faculty
#SBATCH --time=00:10:00
echo should not run
EOF
cat > jobs/queue/j004-login.sbatch <<'EOF'
#!/bin/bash
# lipaudit: kind=login
#SBATCH --time=00:05:00
mkdir -p @RUN@ && echo downloaded > @RUN@/login_result.txt
EOF
git add -A && git commit -qm jobs && git push -q origin work

# --- install and run ---
mkdir -p "$HOME/.lipaudit"
cat > "$HOME/.lipaudit/runner.conf" <<EOF
REPO_URL="$T/origin.git"
CODE_BRANCH="work"
WORK_DIR="$T/work"
RTX_GRES="gpu:rtx6000:1"
SLURM_ACCOUNT="general"
SLURM_QOS="general"
EOF
bash "$ROOT/hpc/runner.sh"   # submits j001, j003 rejected, j004 runs, j002 waits
bash "$ROOT/hpc/runner.sh"   # j001 completes -> j002 submitted
bash "$ROOT/hpc/runner.sh"   # j002 completes

git clone -q --branch hpc-results "$T/origin.git" "$T/check"
cd "$T/check"
st() { sed -nE 's/.*"state":"([^"]*)".*/\1/p' "status/$1.json"; }
fail=0
check() { if [[ "$2" == "$3" ]]; then echo "ok   $1"; else echo "FAIL $1: got '$2' want '$3'"; fail=1; fi; }
check "j001 completed" "$(st j001-ok)" COMPLETED
check "j002 ran after j001" "$(st j002-after)" COMPLETED
check "j003 rejected" "$(st j003-h200-bad)" REJECTED
check "j005 own qos rejected" "$(st j005-qos)" REJECTED
check "j004 login job" "$(st j004-login)" COMPLETED
check "result copied" "$(cat results/j001-ok/result.txt)" "hello from j001-ok"
check "token redacted" "$(cat results/j001-ok/leak.txt)" "token [REDACTED]"
check "gres rendered" "$(grep -c 'gpu:rtx6000:1' "$T/work/runs/j001-ok/job.sbatch")" 1
check "heartbeat exists" "$(test -f status/HEARTBEAT.txt && echo yes)" yes
exit $fail

---
name: handoff-branch
description: Handoff branch for starting a new project/orchestrator: where it lives, what it holds, daily refresh task (3 Dec 2026)
metadata:
  type: project
  modified: 2026-12-03T15:26:44.052Z
---

Tanmay asked (3 Dec 2026) for a always-current handoff so he can start a new project with another orchestrator any time.
Branch `handoff` (orphan, docs only) of GM-Andy/indic-talk: README.md, STATE.md (goal, framing, results, open work, decisions),
CONDITIONS.md (env var names + locations, HPC accounts/queue, Kaggle, Colab, repos, ArticSync commit rules, standards),
PROJECT_INSTRUCTIONS.md (paste-ready), SETUP_CHECKLIST.md, memory/ (snapshot of project memory). Mirrored to
/mnt/project-files/handoff/ (27 Nov account-move kit moved to handoff/old-27nov/). Never put secret values there.

Scheduled task "Refresh handoff branch" (trig_01PrNgodgebLmqzVU3BtkrmT) fires daily 23:47 IST into the thread
"Maintain a project handoff branch", which rewrites the files and pushes.

**Why:** a new orchestrator must be able to pick up without asking Tanmay again.
**How to apply:** when goal, framing, a key result, access or a decision changes, edit STATE.md/CONDITIONS.md on the branch
in place (current state, not history). Related: [[hpc-job-queue]], [[articsync-paper-repo]]

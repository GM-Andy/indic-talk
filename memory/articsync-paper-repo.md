---
name: articsync-paper-repo
description: Public paper repo tanmayBeginsJourney/ArticSync: what is on main, commit identity, standards folder + hooks, mentor-email abstract (2 Dec 2026)
metadata:
  type: project
  modified: 2026-12-02T16:42:50.567Z
---

Set up 2 Dec 2026. Repo github.com/tanmayBeginsJourney/ArticSync (still private; Tanmay flips it public). main = clean port of GM-Andy/indic-talk main (code, manifests, results CSVs, figures, PREREGISTRATION, REPORT, README) as fresh history, plus scripts recovered from archive/claude/project-thread-bqjhb9 (language_bias_test.py, synch_accept_rules.py, compute_bench.py) and a new figure language_bias_all.png. Deck/course files not ported. Saved to the project's repo list.

Commit identity: `Tanmay Mohan <179711518+tanmayBeginsJourney@users.noreply.github.com>`. No AI attribution ever (see MEMORY.md PAPER REPO line). Work on branches, ff-merge clean work to main; indic-talk is the private scratch repo.

Standards: canonical copy /mnt/project-files/articsync-standards/ (writing-rules, Wikipedia AI-signs checklist, Nanda paper advice, paper checklist, banned.txt, lint.py, hooks, AGENT.md). On every fresh clone run `sh /mnt/project-files/articsync-standards/install.sh <clone>` BEFORE the first commit: copies to gitignored .standards/, writes gitignored CLAUDE.md/AGENTS.md, installs commit-msg/pre-commit/pre-push hooks, sets identity. Edit rules in the canonical folder, not in a clone.

Mentor email draft: /mnt/project-files/mentor-email/abstract.md (email + <1,000-char Interspeech abstracts, 4 figures). Abstract leans on: CCA on same frozen multilingual encoders keeps the gap (ratio 2.02, p=0.003), so multilingual pretraining alone is not the claim.

**Why:** every later paper thread commits to this repo and must not leak AI attribution or slop.
**How to apply:** clone, run install.sh, branch, lint prose, ff-merge. Related: [[paper-blueprint]], [[articsync-dec2-state]], [[indic-talk-repo-cleanup]]

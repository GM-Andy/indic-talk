---
name: indic-talk-repo-cleanup
description: GM-Andy/indic-talk cleanup 1 Dec 2026: main = submission/dec2, branch archive bundle, permissions limits
metadata:
  type: project
  modified: 2026-12-01T16:48:58.803Z
---

1 Dec 2026: Tanmay asked to clean up GM-Andy/indic-talk; future paper work goes to a new repo he will create.
- `main` created from submission/dec2 (9b449ad). Default branch is still claude/indic-talk-research-p1r2gp; only GM-Andy (admin) can switch it. Tanmay's token has push, not admin. Private free repo: no branch protection.
- Pushing tags to GitHub is blocked from cloud sessions (proxy 403). All 46 branch tips are archived in /mnt/project-files/archive/indic-talk-all-branches-2026-12-01.bundle (refs/tags/archive/<branch>) plus a branch list txt.
- HPC pollers read tanmayBeginsJourney/hpc-queue (code/* + queue branches), not indic-talk, so deleting indic-talk branches does not affect them.
- Done 1 Dec 2026: Tanmay ran the delete from his laptop. Repo now has 4 branches: main, submission/dec2, docs/figure-reproduction (PR #18 -> main), claude/indic-talk-research-p1r2gp (still default until GM-Andy switches to main). 43 archive/<branch> tags on GitHub hold the deleted branches. Branch deletes and tag pushes are blocked from cloud and need his laptop.

**Why:** later threads would otherwise look for work on deleted branches.
**How to apply:** restore old work with `git fetch origin tag archive/<branch>` (or from the bundle). Related: [[articsync-dec2-state]]

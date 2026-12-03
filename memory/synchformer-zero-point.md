---
name: synchformer-zero-point
description: Synchformer's +0.2 s zero-point lean is in the official pipeline, not our preprocessing; window sweep code location (26 Nov 2026)
metadata:
  type: project
  modified: 2026-11-26T15:27:40.057Z
---

On 26 Nov 2026 the official Synchformer example.py path (LRS3 ckpt 23-12-23T18-33-57), run on the LRS3 clip shipped in its own repo, predicted +0.2 s at true offset 0 on 3 of 5 crop starts and never -0.2 s. Our 08 PCM-wav input path gave identical numbers. So the +0.2 s shift is a model property, not our preprocessing (evidence: one clip only).

Also: the official test transform (EqualifyFromRight) only uses the first 10 s of a clip, and center-crops 224 px.

Window-length sweep inside Synchformer (S = 14..1 segments, 4.8 to 0.64 s, same weights) lives on GM-Andy/indic-talk branch `claude/project-thread-phm8ql`, hpc_next/17_synch_window.*, prereg hpc_next/PREREG_WINDOW.md. Not yet run on TalkVid as of 26 Nov; handed to the HPC thread.

**Why:** later threads otherwise redo the zero-point check or re-apply the hand-made +0.2 s correction as if it were our bug.
**How to apply:** report raw Synchformer outputs; treat the shift as a judge flaw to measure per language. Related: [[indic-talk-project-state]]

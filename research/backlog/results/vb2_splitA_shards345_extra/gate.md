# Validity gate on VB2 r100 clips (80 clips, 20 per language, shifts -2, 0, +2)

Rule (PREREG_JUDGES.md, with r100 instead of r1null, see PREREG_VB2_EXTRA_JUDGES.md): pred_offset(-2) - pred_offset(0) = +2 and
pred_offset(+2) - pred_offset(0) = -2, each within 1 frame, in at least 60% of clips. Synchformer: top class within one class (5 frames) of 0 in at least 50% of English clips.

| judge | clips | both shifts tracked | -2 only | +2 only | Synchformer rule (en, off0 within 5) | gate |
|---|---|---|---|---|---|---|
| avh_base_en | 80 | 0.99 | 1.00 | 0.99 | | pass |
| avh_base_en_rz | 80 | 0.98 | 0.99 | 0.99 | | pass |
| avh_base_vox | 80 | 1.00 | 1.00 | 1.00 | | pass |
| avh_large_vsr | 80 | 0.99 | 1.00 | 0.99 | | pass |
| avh_base_ja | 80 | 0.99 | 0.99 | 1.00 | | pass |
| avh_base_ja_meta | 80 | 1.00 | 1.00 | 1.00 | | pass |
| wav2lip_expert | 80 | 0.62 | 0.75 | 0.76 | | pass (barely) |
| synchformer_as | 79 | n/a (class-based) | | | 1.00 | pass |

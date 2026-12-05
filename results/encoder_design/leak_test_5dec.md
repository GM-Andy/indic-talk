# Offset-leak test, 5 Dec 2026 (scripts/debug_sf_leak.py, hpcq job 261205-145635-debug-sf-leak)

Split-A val clips, 600 windows per checkpoint, seed 0. Chance for 'within 1 of target' is about 0.10.

```
SF-ML_s0.pt  arm=SF-ML-lr1.5e-4  feats=native wshift=False obj=native  windows=600  chance(|d|<=1)~0.10
  A own video, shifted audio         argmax within 1 of target 0.39  exact 0.17  argmax==0 0.03
  B other video, shifted audio       argmax within 1 of target 0.24  exact 0.10  argmax==0 0.02
  C other video, unshifted audio     argmax within 1 of target 0.20  exact 0.09  argmax==0 0.09
  D zero video, shifted audio        argmax within 1 of target 0.10  exact 0.05  argmax==0 0.02

SF-ML-WS_s0.pt  arm=SF-ML-WS-lr1.5e-4  feats=native wshift=True obj=native  windows=600  chance(|d|<=1)~0.10
  A own video, shifted audio         argmax within 1 of target 0.48  exact 0.18  argmax==0 0.12
  B other video, shifted audio       argmax within 1 of target 0.46  exact 0.18  argmax==0 0.14
  C other video, unshifted audio     argmax within 1 of target 0.83  exact 0.71  argmax==0 0.71
  D zero video, shifted audio        argmax within 1 of target 0.32  exact 0.11  argmax==0 0.23

SF-ML-WS_s0.pt  arm=SF-ML-WS-lr1.5e-4  feats=native wshift=True obj=native  windows=600  chance(|d|<=1)~0.10
  A own video, shifted audio         argmax within 1 of target 0.49  exact 0.18  argmax==0 0.12
  B other video, shifted audio       argmax within 1 of target 0.45  exact 0.17  argmax==0 0.14
  C other video, unshifted audio     argmax within 1 of target 0.82  exact 0.72  argmax==0 0.72
  D zero video, shifted audio        argmax within 1 of target 0.33  exact 0.11  argmax==0 0.25

SF-ML-WS2-lr1.5e-4_s0.pt  arm=SF-ML-WS2-lr1.5e-4  feats=native wshift=True obj=native  windows=600  chance(|d|<=1)~0.10
  A own video, shifted audio         argmax within 1 of target 0.42  exact 0.15  argmax==0 0.13
  B other video, shifted audio       argmax within 1 of target 0.41  exact 0.15  argmax==0 0.14
  C other video, unshifted audio     argmax within 1 of target 0.79  exact 0.69  argmax==0 0.69
  D zero video, shifted audio        argmax within 1 of target 0.37  exact 0.13  argmax==0 0.16

SF-ML-Obj-WS_s0.pt  arm=SF-ML-Obj-WS-lr1.5e-4  feats=native wshift=True obj=ours  windows=600  chance(|d|<=1)~0.10
  A own video, shifted audio         argmax within 1 of target 0.43  exact 0.15  argmax==0 0.07
  B other video, shifted audio       argmax within 1 of target 0.35  exact 0.10  argmax==0 0.14
  C other video, unshifted audio     argmax within 1 of target 0.69  exact 0.59  argmax==0 0.59
  D zero video, shifted audio        argmax within 1 of target 0.33  exact 0.10  argmax==0 0.18

SF-SFEnc-LRS3-lr1.5e-4_s0.pt  arm=SF-SFEnc-LRS3-lr1.5e-4  feats=sf_lrs3 wshift=False obj=native  windows=600  chance(|d|<=1)~0.10
  A own video, shifted audio         argmax within 1 of target 0.43  exact 0.43  argmax==0 0.01
  B other video, shifted audio       argmax within 1 of target 0.41  exact 0.41  argmax==0 0.01
  C other video, unshifted audio     argmax within 1 of target 0.26  exact 0.26  argmax==0 0.26
  D zero video, shifted audio        argmax within 1 of target 0.10  exact 0.03  argmax==0 0.01

SF-SFEnc-AS-lr1.5e-4_s0.pt  arm=SF-SFEnc-AS-lr1.5e-4  feats=sf_as wshift=False obj=native  windows=600  chance(|d|<=1)~0.10
  A own video, shifted audio         argmax within 1 of target 0.17  exact 0.05  argmax==0 0.01
  B other video, shifted audio       argmax within 1 of target 0.12  exact 0.04  argmax==0 0.01
  C other video, unshifted audio     argmax within 1 of target 0.04  exact 0.01  argmax==0 0.01
  D zero video, shifted audio        argmax within 1 of target 0.11  exact 0.03  argmax==0 0.00

```

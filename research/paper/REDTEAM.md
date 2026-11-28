# Red-team pass on the draft claims (28 Nov 2026)

Done in the drafting session, not by a fresh-context agent; the protocol's fresh-context red team is still
owed before submission. Each row: the objection as a reviewer would write it, how much it hurts now, and the
planned work that answers it. "Planned" means in START_HERE s4, PREREG_SELECTIVE.md or METHODOLOGY_AUDIT.md;
"gap" means no experiment is planned yet.

## A. Objections to claim 1 (evidence moves confidence)

| # | Objection | Hurts now | Answer |
|---|---|---|---|
| A1 | "Less evidence should lower confidence. That is correct behaviour, not a flaw." | High; it is the first thing a reviewer will say | Report swap AUC next to FR at every dose. The claim is that FR at a fixed threshold rises while discrimination holds, so the right response is a third output, not a lower score. Cells where AUC falls (crf 40, StableSyncNet occlusion, ja-trained AV-HuBERT on VB2) are labelled honest uncertainty in the paper. Planned: confirmatory ladder, split B |
| A2 | "Interpolation and time-stretching create artefacts the judge penalises; speed is not articulation." | Medium | Processing-matched null exists (r099/r101). **Gap:** natural-rate control within speaker (naturally slow vs fast utterances of the same person). Proposed: add to PREREG_CONFIRMATORY as a secondary test |
| A3 | "The training-language swap changes corpus, size and domain, not only language." | High for 1(b) | Planned: size-matched arms (en, ja, en+ja; matched clips; 3 seeds) on clean and dose ladders (START_HERE s4 item 1). Audit asks for a crossover with ko and 5 seeds; decide before freeze |
| A4 | "The flip fails on VB2: the ja-trained model just gets worse everywhere." | Medium | Already conceded in the verdict. Paper states the English-trained side replicates and the symmetric flip is TalkVid-only, unless the size-matched arms show it on VB2 |
| A5 | "11 of 11 judges includes the Wav2Lip expert, which is at chance in your pipeline." | Low, but easy to catch | Report "10 working judges plus the Wav2Lip expert (appendix)". Fix the count in every table |

## B. Objections to claim 2 (harm as filters)

| # | Objection | Hurts now | Answer |
|---|---|---|---|
| B1 | "You have no ground truth. Japanese clips may simply be less synchronous." | High | Three answers. (1) The training swap holds clips fixed and the ranking of languages moves with it, which data-level asynchrony cannot explain. (2) Offset-invariant score in every comparison. (3) Gold set v1 (blind hand labels, PR #16) and the 150-clip human verification pack with Cohen's kappa (planned, START_HERE s4 item 6) |
| B2 | "Language is confounded with dataset, channel, face and recording conditions." | High for between-speaker gaps | ja gap in all three datasets with per-dataset thresholds; channel-clustered CIs (planned); 600 new speakers per language (planned, early-January freeze); VB2 split B once |
| B3 | "The 1% FAR cutoff rests on one to three negatives per clip." | High for current dev numbers | 20 swap donors per clip plus hard shifts (adopted in PREREG_SELECTIVE; must be adopted in PREREG_CONFIRMATORY too) |
| B4 | "Forking paths: 11 judges, 5 languages, many doses, 1% and 5% FA thresholds." | High | The dose tables used 5% FA, D2 and the benchmark 1%. PREREG_CONFIRMATORY must fix one operating point per claim, a fixed-sequence primary family with BH for secondaries, a specification curve, and one unblinding (audit) |
| B5 | "Clean-clip gaps are small; your own ledger says no clean gap is a significant decision harm at 5% FA." | High if the abstract overstates | Lead with degradation-exposed harm and the yield audit; state the clean filter yield ratio (0.81 on dev) honestly. LEDGER A row "clean-clip gaps are decision-level harm" is narrowed and must not reappear |
| B6 | "So what? You never show that filtering hurts a generator." | Medium | **Gap.** Cross-dubbing was closed (LEDGER B). Answer in text: filter composition is the measured harm; downstream training effect is a stated limitation. A cheap option: language and articulation mix of the retained set under each filter (yield audit, already planned) |
| B7 | "Hindi shows a gap in MultiTalk and none in TalkVid. Why trust Japanese?" | Medium | Japanese replicates in all three datasets; Hindi does not, and the paper says so (LEDGER A) |
| B8 | "Lip-speed terciles come from MediaPipe, which may track some faces worse." | Low | The causal claim rests on within-clip edits (speed, fps, occlusion); the tercile analysis is secondary and adjusted for language and dataset |

## C. Objections to claim 3 (fix)

| # | Objection | Hurts now | Answer |
|---|---|---|---|
| C1 | "Multilingual training reducing a language gap is expected; split conformal is textbook." | High for novelty | Name both as known methods. The contribution is the measured size-matched effect, the dose augmentation tested on held-out doses, and the fact that re-scoring baselines (cohort z) do not do this. Do not brand the methods |
| C2 | "Your earlier abstention judges failed. Why would this one work?" | High | XWC-M builds its evidence bins from correspondence-free features, the stated reason EASJ failed. SJ-H1 and SJ-H3 are kill tests; if they fail, the paper reports three negative abstention results (planned, PREREG_SELECTIVE Part A) |
| C3 | "The conformal guarantee is for English only." | Medium | Stated in the prereg and in limitations; the non-English false accept rate is measured (SJ-H3: <= 2%) |
| C4 | "The SyncNet en+ja fine-tune result starts from a MultiTalk English fine-tune that was worse than pretrained." | Medium | EDA-FT reruns all arms with the same code and size, compared with stock as well as plain FT (PREREG_SELECTIVE Part B) |

## D. Novelty and framing

| # | Objection | Answer |
|---|---|---|
| D1 | "Thresholds magnifying group disparities is known (NIST IR 8280, Jones et al. 2021)." | Cite it in the introduction as the known mechanism; claim the AV-sync evidence, the causal swap, the benchmark and the fix (lit/novelty.md) |
| D2 | "Align Then Reason already calibrates across languages." | It uses a text-conditioned dubbing judge and synthetic corruptions; we test speech judges used as filters, with interventions |
| D3 | "Your own first explanation was an offset artefact. How do we know this one is not?" | Offset-invariant scoring in every comparison, offsets reported per group, and the offset confound written up as a methods finding |

## E. Inconsistencies found in our own records (fix before writing results)

1. redteam_verdict.md says in its 02:40 section that Synchformer shows language-selective harm under
   degradation, and in its "feed to sibling workers" section that Synchformer does not show the training
   prior. The later section predates the dose result. The paper should use the dose result and say that
   Synchformer's clean-clip gap is small.
2. Dose tables use 5% FA on English swaps at v_null; D2 and the benchmark use 1% FA. Pick one per claim in
   PREREG_CONFIRMATORY.
3. The PJ gate reports stock SyncNet FRR 28.6% at 1% FAR on VB2 dev, while the benchmark reports 7.7% on VB2.
   They likely use different negatives (LEDGER B says PJ and cohort scores use a different negative). Check
   before any table puts them side by side.
4. The abstract's {n_judges} must count judges with a working pipeline only (A5).

# Experiments 1 and 4: results (7 Dec 2026)

3 seeds, clean video, identical encoders unless stated. FRR = genuine clips wrongly rejected at 1% English
wrong-audio acceptance. G = non-English FRR minus English FRR (points). 95% speaker-clustered CIs.

## Experiment 1: does our judge's zero gap on unseen languages survive identity-matched wrong audio?

The planned same-speaker version of the six-language set does not work: only 200 of 733 clips have a second clip
from the same speaker (79 speakers), and none is English, so no threshold can be set. I added a stronger control
that works for every clip: the wrong audio is the clip's own audio from a distant moment (at least 1.2 s away).
Same voice, same recording, different words.

| Judge (MMS + MultiVSR encoders) | Unseen languages, other speaker: FRR / G | Unseen languages, same clip: FRR / G | Held-out speakers, same speaker's other clip: FRR / G |
|---|---|---|---|
| ArticSync | 1.4 / -0.4 [-3.0, 1.6] | 0.0 / 0.0 | 17.2 / 9.1 [2.5, 18.2] |
| Synchformer's network, our objective | 8.2 / 7.4 [4.1, 11.6] | 4.8 / 6.6 [3.0, 9.7] | 17.2 / 7.5 [2.3, 13.9] |
| SyncNet's network | 6.4 / 1.7 [-2.5, 5.8] | 5.1 / 1.5 [-2.8, 4.9] | 23.0 / 11.4 [5.3, 18.6] |
| Synchformer's network and objective | 100 / 0.0 | 98.9 / 1.7 | 96.9 / -2.6 |

- On unseen languages the result survives: our network vs Synchformer's network with our objective, gap
  difference 6.6 [3.0, 9.7] with same-clip wrong audio. Caveat: ArticSync is at the floor (0.0% FRR), so its zero
  gap is partly a ceiling on an easy test.
- On held-out speakers of the training languages, with the same speaker's other clips, every trained judge shows a
  language gap of 7 to 11 points, and ArticSync is no better than Synchformer's network (difference -1.6
  [-9.4, 5.1]). So the zero-gap claim is specific to unseen languages.
- Open question: the same-clip test is far easier (ArticSync 0.1% on held-out speakers) than the other-clip test
  (17.2%). Some of a speaker's other clips may come from the same video and overlap in time, which would make
  them partly in sync. This needs a check before either number goes in the paper.

## Experiment 4: why the gap appears with multilingual encoders but not English-only ones

The dev-set puzzle does not replicate on the held-out sets. Swapping both encoders to English-only does not remove
the gap on held-out speakers (other-speaker G 4.5 to 5.4; same-speaker 9.1 to 6.8, CI of the change [-9.0, 3.4]).
On unseen languages no swap changes the gap (all CIs include zero).

| One-encoder swap (ArticSync network) | Change in G, held-out, other speaker | Change in G, held-out, same speaker | Change in G, unseen languages |
|---|---|---|---|
| Speech MMS to English-only (wav2vec 2.0) | -0.7 [-4.1, 3.2] | +0.2 [-5.3, 4.7] | +1.2 [-2.6, 2.9] |
| Lips multilingual to English-only (VTP only) | -3.7 [-7.3, 0.8] | -5.3 [-13.5, -0.6] | +1.2 [-1.4, 3.5] |
| Both to English-only | +0.9 [-3.6, 4.7] | -2.3 [-9.0, 3.4] | +2.3 [-1.0, 5.0] |

(Negative = the swap lowers the gap.)

- The only signal: dropping the multilingual lip encoder lowers the gap on held-out speakers of the training
  languages (significant only with same-speaker wrong audio). Adding an English-only speech encoder on top brings
  it back, so no single encoder explains the gap.
- The multilingual lip encoder does matter for accuracy: without it FRR on the same-clip test rises from 0.1% to
  5.7%.
- Conclusion for the cause story: in our judge the encoders' pretraining language does not set the language gap.
  Experiment 5 (training language under control) has to carry the cause claim.

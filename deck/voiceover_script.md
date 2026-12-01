# Voiceover script, Dec 2 deck (17 slides, target 7:00)

Timings assume 150 words a minute; total 6:58. The slides carry the numbers and definitions; the voice carries the reasons, the intuition, what surprised us and the caveats.

## 1. Cover (0:00 to 0:11, 27 words)
This project began as a lip-sync model for Japanese. It became a study of the judges that grade lip-sync, because they kept failing our real Japanese clips.

## 2. The task (0:11 to 0:36, 62 words)
These judges sit inside talking-head and dubbing pipelines. They decide which clips go into training sets, and papers report their scores as sync quality. So a false rejection deletes real data. If that happens more often in one language, that language ends up with less training data and worse models. That is the failure we track for the rest of the talk.

## 3. Dataset (0:36 to 0:57, 53 words)
The split matters more than the size. Every test speaker is new, so a judge cannot pass by remembering faces. Korean and Mandarin never appear in training, which lets us separate language from speaker. Most clips are ordinary web video, and that is why even real clips drift by a frame or so.

## 4. Synchformer (0:57 to 1:29, 80 words)
Synchformer is the closest thing to a modern standard. The idea is to first learn what short pieces of sound and face look like together, and only then learn timing on top of that. Its answer is an offset, not a yes or no. Taking its top guess at face value throws away four in ten real clips, because on our videos its zero point falls between two classes. So we threshold the probability it puts on zero offset instead.

## 5. SyncNet and AV-HuBERT (1:29 to 2:00, 79 words)
These two stand for the older school and the self-supervised one. SyncNet is small and was trained on English television. Dubbing papers still report it, so its biases spread. AV-HuBERT never learned sync at all. It learned to fill in masked speech from lips and sound, and its features turn out to line up in time well enough to use as a judge with no extra training. That made it the strongest published baseline, which we did not expect.

## 6. One threshold for every judge (2:00 to 2:28, 68 words)
The only fair comparison between models is at a fixed error rate. We fix it on English because that is where these judges are strongest. Any extra rejection in another language then shows up as a cost paid outside the judge's comfort zone. The forehead condition is there to rule out a lazy explanation: if damage anywhere on the face hurt, the problem would not be about lips.

## 7. Establish (2:28 to 2:55, 69 words)
Our first guess was that Japanese is simply harder to lip-read. If that were the whole story, hiding the mouth should hurt every language by about the same amount. It does not. Japanese and Korean fall much further than English. That fits a judge that, once lip evidence runs out, leans on something it learned from English speech. It is still only a hint, because these are different speakers.

## 8. Diagnose: swap the training language (2:55 to 3:18, 58 words)
To turn the hint into evidence, we need the same test clips with only the training language changed. That is this experiment. Each version does better on its own language, so the training language itself causes part of the gap. The shuffle control tells us the advantage is not an accident of how seeds or speakers were split.

## 9. Two cheap fixes (3:18 to 3:45, 67 words)
Before building anything new we tried the cheapest fixes. Training on Japanese helps Japanese, but Korean stays bad, so you would need data for every language you care about. Normalising features helped when the mouth was hidden and did nothing for new speakers. Both point at the features, so the plan became: start from features that have already heard many languages, and keep the trained part small.

## 10. ArticSync (3:45 to 4:20, 87 words)
Lip-reading and speech models have already learned from far more multilingual data than we could ever collect. So we freeze them and train only a small mapping into a shared space. It is kept small so it cannot memorise our three training languages. The lip side is honestly a mix: the front end was trained on English, and the encoder on top of it on thirteen languages. The score compares near-zero delays against far ones, so audio that merely sounds like speech in general gets no credit.

## 11. What the model sees (4:20 to 4:41, 52 words)
This is the picture to remember. A real clip gives a sharp bump at zero. Shift the audio and the bump moves with it. Another speaker never forms a clear bump. We chose the cleanest of nine clips for this slide; on the others the peak lands within two frames of zero.

## 12. Losses (4:41 to 5:04, 58 words)
Each loss teaches one behaviour. The frame loss lines up individual frames. The delay loss makes the clip commit to one delay, or to wrong speaker. The score loss sets the scale we put the threshold on. The degraded loss keeps the answers stable when lip evidence gets weak, which is exactly where SyncNet fell back on English.

## 13. Results (5:04 to 5:39, 88 words)
These speakers were never used for training or tuning, and we scored them once. The gain is largest on Korean, which the model never trained on and where SyncNet struggled most. It is also cheaper to run. On the same GPU slice, a ten-second clip takes a quarter of Synchformer's time, though it holds more weights in memory, because the frozen encoders are large. One caveat: we had planned to lead with a bigger variant of this model. The two tie here, and we present the simpler one.

## 14. Is the gap left a language effect? (5:39 to 6:04, 61 words)
A smaller gap could still be a language effect. So we ask how big the gap gets when the language labels mean nothing. For ArticSync the real gap is no bigger than that. That is absence of evidence. It does not show the model is fair. English is still its easiest language, and with the mouth hidden a gap comes back.

## 15. What each part does (6:04 to 6:26, 55 words)
We expected the fancier pieces to help, and they did not. The surprise came from the ablations. Without normalisation the model rejects fewer real clips, but it gets much worse at catching late audio. We kept the model we had fixed in advance, because picking the winner here would be tuning on the test set.

## 16. Where it is not better (6:26 to 6:44, 46 words)
If your video is heavily compressed or the mouth is hidden, ArticSync is no better than Synchformer, and for small timing errors you should use its offset estimate rather than its score. Spotting generated dubs is a different problem, and none of these judges solves it.

## 17. Closing (6:44 to 6:58, 35 words)
The practical advice is to check a sync judge language by language before you filter data with it. Everything here uses public data, and the code and clip lists are in the repository. Thank you.

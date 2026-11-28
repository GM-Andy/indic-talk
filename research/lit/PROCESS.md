# How we work: advice from great researchers, turned into a process for this paper

28 Nov 2026. Sources are listed at the end. Advice is paraphrased, not quoted, unless marked.
Purpose: keep high ambition without drowning in scattered experiments.

## 1. What the best advice says (ten points)

1. **Work on an important problem, and know why it is important.** Hamming asked his colleagues
   "what are the important problems in your field, and why aren't you working on them?" Important
   means there is a reasonable attack, not only that the topic is big. (Hamming 1986)
2. **Pick problems by two axes: how hard and how interesting.** Alon's map: feasibility against
   interest. Early projects should be easy and interesting. Expect to get lost in "the cloud" of
   confusing results; that is where new questions come from, so do not panic and do not jump
   to a different project. (Alon 2009)
3. **Goal-driven beats idea-driven for a small team.** Schulman: pick a goal that matters (a
   capability or an understanding), not a trick looking for a use. Keep a notebook, review it
   weekly, and keep a list of ideas you killed and why. (Schulman 2020)
4. **One paper, one idea.** Peyton Jones: a paper exists to convey one clear, sharp idea; write the
   paper first and let it drive the research; state contributions as refutable claims, with
   evidence for each. Freeman: the reader should be able to state the contribution in one
   sentence after the abstract. (Peyton Jones 2004; Freeman, "How to write a good CVPR submission")
5. **The introduction answers five questions.** Widom: what is the problem, why is it interesting
   and important, why is it hard (why naive approaches fail), why it has not been solved before
   (or what is wrong with prior solutions), and what are the key parts of our approach and results,
   including limits. (Widom 2006)
6. **Context, content, conclusion, at every level.** Mensh and Kording: each paper, section and
   paragraph opens with context, delivers content, and closes with the conclusion it supports.
   Decide the central contribution before writing, and design figures around it. (Mensh and Kording 2017)
7. **Outline before data, and write while you work.** Whitesides: a paper is an organised
   description of hypotheses, data and conclusions; write the outline (with figures and tables)
   early, use it to see which experiments are still missing, and stop doing experiments that do
   not fill a hole in the outline. (Whitesides 2004)
8. **Be honest about what kind of claim each result is.** Lipton and Steinhardt list four habits
   that hurt ML papers: not separating explanation from speculation, not finding the real source
   of gains (missing ablations), "mathiness", and misused language (suggestive names, overloaded
   terms). (Lipton and Steinhardt 2018)
9. **Depth over breadth, and do the boring checks.** Karpathy: pick a few problems and get to the
   bottom of them; look at the data yourself; a strong paper usually has one core idea plus a lot
   of careful work showing it holds. (Karpathy 2016)
10. **Courage and open doors, but with focus.** Hamming: keep the door open (talk to people who
   will tell you what matters), and plant the seed of greatness in each problem, while working
   steadily rather than in bursts. Small steady gains compound. (Hamming 1986)

## 2. The failure mode we are guarding against
Ambition without a spine gives a hundred interesting results and no paper. The cure in all the
sources above is the same: fix the one-sentence claim first, then let it decide which experiments
are worth running, which go to the appendix, and which are dropped.

## 3. Our process (follow in order; each step has a stop rule)

| Step | What we do | Done when | Stop rule |
|---|---|---|---|
| 1. One sentence | Write the claim as one refutable sentence (see NARRATIVE.md). | Tanmay can repeat it after one read. | If it needs "and" twice, it is two papers. Cut. |
| 2. Outline with empty figures | Draft title, abstract, 5-question intro, and Figures 1 to 5 as empty boxes with the number each must show. | Every figure has a stated prediction and a kill result. | No experiment that does not fill a box. |
| 3. Evidence ledger | For each claim: status (supported, exploratory, killed), source file, judge, dataset, CI. | Every box links to a row. | A claim with only exploratory evidence cannot go in the abstract. |
| 4. Fill boxes cheapest first | CPU reanalysis of existing scores, then s24 runs, then large runs. | Each box has its preregistered confirmatory run. | Kill a box after one clean null; write it in the journal. |
| 5. Red team | A fresh reader tries to break each claim (bug first, then confounders, then alternative explanations). | Each objection has a written answer or the claim is narrowed. | If the headline does not survive, rewrite step 1, not the figures. |
| 6. Write | Context, content, conclusion per paragraph; numbers from macros; limitations stated in the intro. | Two outside readers state the contribution in one sentence. | No new experiments after freeze (6 Dec) except to fix a bug. |

## 4. Weekly rhythm (Schulman, Hamming)
- Monday: reread the one-sentence claim and the outline. Ask: is this still the most important
  thing we could show? Update the killed-ideas list.
- Daily: one line per result in `journal.md`; promote to the ledger only after it is checked.
- Friday (Hamming's "great thoughts time"): one hour on the big question only. What would make
  people in this field change their practice?

## 5. How to judge a new idea mid-project (two-minute test)
1. Which figure box does it fill? If none, park it in `ideas_parked.md`.
2. Does it change a claim from exploratory to supported, or kill a claim? If neither, skip it.
3. Cost in GPU-hours and in Tanmay-hours, and the decision it informs. Cheapest decisive version first.

## Sources
- R. Hamming, "You and Your Research", Bellcore talk, 1986. https://www.cs.utexas.edu/~dahlin/bookshelf/hamming.html
- U. Alon, "How to choose a good scientific problem", Molecular Cell 35, 2009. https://li.me.jhu.edu/wp-content/uploads/Alon_2009.pdf
- J. Schulman, "An Opinionated Guide to ML Research", 2020. https://pengsida.net/files/John_Schulman_How_to_do_research.pdf (copy)
- S. Peyton Jones, "How to write a great research paper", Microsoft Research. https://www.microsoft.com/en-us/research/academic-program/write-great-research-paper/
- J. Widom, "Tips for Writing Technical Papers", 2006. https://cs.stanford.edu/people/widom/paper-writing.html
- W. Freeman, "How to write a good CVPR submission" (slides). https://courses.csail.mit.edu/6.869/lectnotes/lect23/lect23-slides.pdf
- B. Mensh and K. Kording, "Ten simple rules for structuring papers", PLoS Comput Biol, 2017. https://pmc.ncbi.nlm.nih.gov/articles/PMC5619685
- G. Whitesides, "Whitesides' Group: Writing a Paper", Advanced Materials, 2004. https://gmwgroup.harvard.edu/publications/whitesides-group-writing-paper
- Z. Lipton and J. Steinhardt, "Troubling Trends in Machine Learning Scholarship", 2018. https://arxiv.org/abs/1807.03341
- A. Karpathy, "A Survival Guide to a PhD", 2016 (blog, karpathy.github.io).

---
name: model-internals-deliberation
description: First-principles teardown of an ML system and the models inside it - draw the full pipeline and each model's real internal architecture (from its own config and source code, not memory), judge every component's usefulness for THIS task and regime, research how each one could be customised (project intel, papers, web search), and turn the findings into ranked, cheap-first experiments. Use this whenever progress has stalled ("accuracy is stuck", "fine-tuning stopped helping", "what else can we change?"), when someone asks to look inside a model, deliberate on architecture, question what each part is for, find levers beyond more training data, or "think about model internals" - for LLMs, encoders, rerankers, vision or speech models alike, and even if they only name one component.
---

# Model internals deliberation

The goal is to find levers that nobody asked for. The user should never have to say "try looped transformers" or
"turn off the sparsity": the agent finds such ideas itself by asking, part by part, what that part was designed for, and
how the current task differs from that design.

Every pretrained component was built for someone else's regime: chat, phones, long documents, open generation,
benchmark leaderboards. Our task almost always uses a narrow slice of that. The mismatch between the design regime and
our regime is where both the waste and the opportunity live. This skill is a procedure for finding those mismatches
systematically and turning them into experiments.

## Outputs

Write one durable document in the project (e.g. `docs/ARCHITECTURE.md`; reuse it if it exists) containing:
1. a diagram of the whole system, end to end;
2. a diagram of each model's internals as actually used;
3. a component table: built for / our use / verdict / lever / rule class;
4. a short "why progress stalled" section backed by measured numbers, if that is the context;
5. a ranked experiment list, cheapest and most informative first, each with a decision rule;
6. honest limits: what the rules, hardware or evidence do not allow.

Then launch the cheap probes (zero-shot, inference-only) if compute is available, and pre-register them wherever the
project records experiments.

## Procedure

### 1. Ground truth before opinions

Read the real artefacts, because memory of "how model X works" is often a version behind and quietly wrong:
- every model's `config.json` (and its text/vision/audio sub-configs), parameter counts, dtypes, tokenizer files and
  model card;
- the installed library's modelling source for the forward pass (for example
  `transformers/models/<arch>/modeling_<arch>.py`, or the vLLM model file). Look for anything non-standard: shared or
  tied weights, KV sharing, sparsity, extra residual streams, per-layer inputs, soft-capping, special norms, and how the
  output head is computed;
- how the project actually calls each model: prompt or input template, pooling, truncation lengths, batch and padding
  side, which output is read (for example the first-token logprob of a few labels), precision and serving engine;
- the data regime, measured rather than assumed: input length distribution in the model's own tokens, number of output
  classes or tokens, corpus size, throughput needs, hardware.

Also collect what the project already knows: the experiment ledger or notes, closed levers and their numbers, findings
documents, competitor and forum intel, rules. Grep before proposing, so you never re-propose something already
measured, and so you can cite the numbers.

### 2. Draw it

Draw two levels in plain-text diagrams (they survive any viewer):
- **System**: inputs -> every stage (retrieval, ranking, selection, prompt building, model, readout, post-processing) ->
  output, with the sizes that matter on the arrows (k, token counts, dims).
- **Inside each model**: embeddings -> blocks (group identical layers; mark the layers that differ) -> head -> what we
  read. Annotate what is unusual. Mark what is dead in our use (towers never fed, heads never read, positions whose
  output is discarded).

Drawing forces precision. If you cannot draw a part, you have not read enough of the source yet.

### 3. Interrogate every component

For each box in both diagrams, answer these questions in order. Write the answers down, even when the answer is
"fine, leave it". The value is in not skipping parts.

1. **Design intent**: what problem was this part built to solve, and for which regime (device, context length,
   modality, task, data)?
2. **Our regime**: what does our task actually ask of it? Use the measured numbers from step 1.
3. **Mismatch**: is it (a) dead weight, (b) harmless, (c) useful, (d) mistuned for us, or (e) structurally limiting?
   Say why, with a mechanism, not a vibe.
4. **What is it costing us?** Accuracy, robustness, memory, training signal, calibration, reproducibility.
5. **Free variables**: which knobs are fixed only by convention (order, depth, which layer is read, which positions
   matter, precision, loss, what is frozen, what is shared)?
6. **Inversions and extremes**: what if this part were removed, repeated, moved earlier or later, read from instead of
   written to, made dense instead of sparse (or the reverse), trained instead of frozen (or the reverse)?
7. **Consequences of structure**: follow information flow. With causal attention, what can see what? Which tokens'
   representations are fixed before the relevant information arrives? Which layers can still change what? Where is the
   decision actually made? Many of the best levers come from tracing this.
8. **Lever**: the concrete change, its cost, and its rule class (step 5).

Use `references/lever_catalogue.md` as a prompt for question 6. It lists families of interventions per component type
(depth and recurrence, readout, attention, sparsity, embeddings, objective, precision, data shaping, and more). Read it
to widen the search, not to tick boxes: the best lever is often a combination, or something specific to this
architecture that the catalogue only hints at.

### 4. Research each serious candidate

For every component judged (d) or (e), and every lever that looks promising:
- check the project's own intel first (ledger, findings, papers folder, forum dumps);
- then search the web: recent papers and repos on that mechanism ("retrofitting recurrence into pretrained
  transformers", "logit lens early exit", "activation sparsity quality cost", "label-restricted fine-tuning loss",
  "<architecture name> KV sharing", and so on). Search by mechanism and by architecture name; read the abstracts and
  key results, and note what transfers to our size and regime;
- record one line per source: claim, setting, size of effect, and whether it applies here.

Prefer evidence that matches our scale. A trick reported on a 70B model or on long-context tasks may not transfer to
a 4B model reading 200 tokens.

### 5. Classify by the rules

Most competitions and products constrain what may change. Sort every lever into:
- **A, clearly allowed**: data, prompt text and order, training objective, adapter placement, hyper-parameters,
  serving settings that the rules do not mention;
- **B, grey**: same weights and same number of calls, but a changed inference graph (looping layers, reading an
  intermediate layer, disabling a trained-in sparsity, attention steering). Study freely, but do not ship without a
  ruling, and draft the question for the user;
- **C, not allowed**: new learned modules, other models, more calls than allowed, anything the rules exclude.

State the class next to each lever. Never let a class-B result reach a submission silently.

### 6. Rank and design experiments

Order by information per GPU-hour:
1. **Zero-training probes first** (minutes): logit lens or readout per layer, zero-shot loops and skips, sparsity
   on/off, precision and backend flip rates, attention mass on the evidence, oracle inputs (give the model the perfect
   evidence or the perfect retrieval). They tell you where the headroom is before you train anything.
2. **Controls that make later results readable**: a null fine-tune (same settings, data the model has already seen),
   a seed rerun (churn floor), and a clean-subset judge (how much of the benchmark is broken). Without these, a
   +/-1 point difference is uninterpretable.
3. **Cheap trained changes** in class A (objective, order, adapter placement).
4. **Retrofits** (training in a changed graph) only where a probe showed tolerance or headroom.

For each experiment write, before running: the change, the comparison it is paired against, the prediction with a
band, and the adopt/reject rule. Hold everything else fixed (data, steps, seed) so only one thing moves.

`references/probe_recipes.md` has implementation notes: re-implementing a forward pass with a layer schedule, a
fidelity check against the stock forward, logit-lens readout through the model's own head, label-restricted losses,
and the pitfalls seen in practice.

### 7. Report

Lead with what changed in our understanding, then the table, then the experiment list. Keep jargon explained in one
line where the reader may not know it. Report what is measured separately from what is hypothesised. If something
failed or could not run (for example an engine that cannot load a dtype), that is a finding: report it.

## Habits that keep this honest

- **Measure the regime and the structure; don't assume them.** One measured number ("prompts are ~190 tokens, inside
  the 512 window") can retire a whole class of ideas, or open one.
- **Every claimed mechanism needs a probe that could falsify it.**
- **A component being clever is not a reason to keep it.** A component being odd is not a reason to remove it. The
  question is always fit to our regime.
- **Reuse before adding.** The strongest levers reuse what is already there (same weights, more passes; same head, an
  earlier layer; same data, a better loss) and cost no inputs, tokens or new parameters.
- **When training stops helping, suspect the measurement before the model**: broken benchmark items, coin-flip churn,
  and seed variance can each be as large as the effect being chased.
- **Don't stop at the first good idea.** Finish the pass over every component; the diagram makes skipped parts visible.

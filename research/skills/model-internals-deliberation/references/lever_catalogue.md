# Lever catalogue (prompts for "what could this component become?")

Use this to widen the search in step 3, question 6. Each family lists the question to ask, typical interventions, when
they tend to pay, and the usual risk. It is not a checklist; the best lever often combines families or is specific to
the architecture being read.

## Contents
1. Depth and recurrence
2. Readout (where and how the answer is taken)
3. Attention and information flow
4. Feed-forward, sparsity, routing
5. Embeddings, tokenizer, positions
6. Residual-stream extras (multi-stream, low-rank, per-layer inputs)
7. Normalisation, soft-capping, calibration
8. Training objective and what is trained
9. Adapters and capacity placement
10. Input shaping (order, format, compression)
11. Precision, backend, determinism
12. Retrieval-side models (embedders, rerankers)
13. Dead weight and serving footprint
14. Measurement levers (when the model is not the bottleneck)

## 1. Depth and recurrence
Ask: is the answer still forming at the last layer (wants more depth), or formed early and degraded later (wants
less)? Can the same weights be applied more than once?
- Looped or recurrent depth: repeat a block of layers k times at inference (zero extra parameters, zero extra input
  tokens). The block to loop matters: layers that read but do not write shared state (for example KV-shared layers)
  are natural candidates, because repeating them only adds re-reading passes.
- Layer duplication in place (each layer twice), or repeating middle layers (often the most interchangeable ones).
- Early exit or layer skipping (if the top layers add noise for this task).
- Retrofitting recurrence: fine-tune in the looped schedule so the weights adapt to it; zero-shot looping usually
  degrades a pretrained model, a short adapter fine-tune can recover it.
- Pays when the task needs multi-step composition at a single decision point and generated reasoning tokens are
  costly or have failed. Risk: changes the inference graph (often grey under fixed-model rules).

## 2. Readout
Ask: where is the decision read, from what, and over which outputs?
- Logit lens or tuned-lens readout per layer: decode intermediate states through the model's own final norm and head.
- Read the best layer (if it beats the last) or average a few layers' label scores.
- Restrict the readout to the valid labels and their token variants (already common); check variant sets are
  complete (case, leading space).
- Readout position: last prompt token vs a dedicated answer cue token.
- Contrastive readouts (with vs without context) usually need a second call: check the rules.

## 3. Attention and information flow
Ask: under the causal mask, which tokens can see the information they need, and at which layers?
- Input order: put the conditioning information (the question) BEFORE the material it should shape (the evidence),
  so that material is encoded knowing the question. Untrained models may resist a new order; a reader trained on it
  may not.
- Shared or frozen key/value memories: if upper layers reuse lower-layer K/V, evidence is never re-encoded after that
  point; levers are order, looping the reader layers, or moving the sharing boundary (grey).
- Sliding windows vs global: if inputs are shorter than the window, the distinction is moot (check before spending
  effort).
- Attention steering or temperature on chosen spans or heads (inference-time, no new parameters; grey).
- Retrieval or "needle" heads: find heads that attend to the answer span; use their mass as a diagnostic.

## 4. Feed-forward, sparsity, routing
Ask: was a sparsity or routing scheme added for efficiency on hardware we don't have?
- Top-k or threshold activation sparsity: turn it off at inference and measure; if the weights were trained with it,
  try a short adapter fine-tune in the dense configuration.
- Mixture-of-experts: routing temperature and top-k at inference; expert usage on our domain.
- FFN width (nested or Matryoshka models): we usually want the widest; check we are not on a sub-model by accident.

## 5. Embeddings, tokenizer, positions
Ask: how do our rare strings (identifiers, numbers, units) get tokenised and represented?
- Tokenisation of the domain: digit splitting, identifiers broken into many pieces, cost in the metered tokenizer vs
  the model's tokenizer (they can differ).
- Per-layer or auxiliary embedding tables: often carry token identity deep into the network; unfreezing selected rows
  for domain identifiers is possible but risky.
- Positional encoding base and length: irrelevant for short inputs, decisive for long ones.

## 6. Residual-stream extras
Ask: does the model have parallel streams, low-rank side paths or per-layer inputs, and does our readout or
intervention respect them?
- Any re-implementation, probe or loop must carry these exactly (the readout path may unembed several streams).
- Adapters can target their projections too, if the rules allow.

## 7. Normalisation, soft-capping, calibration
Ask: does anything compress or bias the scores we act on?
- Logit soft-capping compresses margins: argmax unaffected, confidence-based gating affected.
- Label prior bias (for example a TRUE/FALSE skew): fix through balanced training data rather than tuned offsets if
  the test prior is unknown.
- Temperature or calibration only matters if scores feed later decisions.

## 8. Training objective and what is trained
Ask: does the loss train exactly the decision we serve?
- Label-restricted cross-entropy: softmax over the valid answer labels at the readout position (logsumexp over each
  label's token variants) instead of a full-vocabulary LM loss. It matches the serving rule, frees memory (one row of
  logits per example), and allows bigger batches and longer inputs.
- Margin or ranking losses; focal loss for hard items; class balancing.
- Consistency losses: the same item under several input views (different evidence windows or orders), with a KL term
  between their answer distributions, for robustness to upstream errors.
- Distillation from a stronger model's label distribution, if offline data generation is allowed.
- Which parts are frozen: embeddings, norms, heads, auxiliary tables.

## 9. Adapters and capacity placement
Ask: is capacity the limit at all? (A null fine-tune and a seed rerun answer this.)
- Adapter rank and placement (attention vs FFN vs specific layers); adapters on projections that are never computed
  (for example K/V in shared layers) are wasted.
- Merge vs runtime adapters: some architectures misbehave with runtime adapters; serve merged weights.
- Weight averaging (soups) across fine-tunes of the same base.

## 10. Input shaping
Ask: is the input built for how this model reads, or for how a human reads?
- Order (see 3), separators, section labels, headers for tables, keeping structure such as list lead-ins and table
  headers inside evidence windows.
- Compression: what is the token floor, and where does accuracy start falling? (Often closed early; check notes.)

## 11. Precision, backend, determinism
Ask: will the same answers come out on the judge's hardware?
- Flip rate between runs, precisions (bf16, fp16, fp32), engines (vLLM vs HF eager), batch sizes. Some engines cannot
  load some architectures in some dtypes: that is a finding.
- Low-margin items flip first; report flips with the margin distribution.

## 12. Retrieval-side models
Ask: is the input format the one the model was trained on? Is anything truncated? Is the ranking signal saturated?
- Query and document templates and instructions; pooling type (last token, mean, CLS); max lengths vs measured
  lengths; pair separators for cross-encoders.
- Token-level late interaction from the same embedder (multi-vector scoring) without a new model.
- Saturation test: if repeated fine-tunes land within noise, stop and move on.

## 13. Dead weight and serving footprint
Ask: what is loaded and computed but never used?
- Unused modality towers, heads, generation machinery when only one token is read, KV caches for a single prefill.
- Removing them rarely changes accuracy but can cut load time, memory and reproduction risk; check the rules about
  modifying model files.

## 14. Measurement levers
Ask: is the benchmark measuring the model, or its own defects?
- Oracle inputs (perfect evidence) split the loss into retrieval vs selection vs reading.
- Strong-model judges on the gold source flag unanswerable or mislabelled items; report results on the clean subset.
- Null fine-tune and seed reruns give the churn floor; differences inside it are not findings.

# Probe recipes and pitfalls

Implementation notes for the cheap probes in step 6. Adapt the names to the architecture you actually read.

## Re-implementing a forward pass with a layer schedule
- Copy the body of the library's text-model `forward` (embeddings, any per-layer inputs, positional embeddings, masks,
  extra residual streams, shared-state dictionaries) into your own function that takes a `schedule`: a list of layer
  indices, which may repeat or skip.
- Build masks with the library's own helpers (for example `transformers.masking_utils.create_causal_mask` and the
  sliding-window variant), passing the same arguments the stock forward passes.
- Carry every side structure exactly: per-layer inputs are indexed by the layer index, shared K/V dictionaries are
  written only by the layers that store them, multi-stream residuals must be unembedded the way the stock code does.
- Run without a KV cache (a single prefill), batch 1 and no padding, so masks and positions are trivial.

## Fidelity check (do not skip)
Before trusting any variant, run the stock `model(input_ids).logits` on ~20 inputs and confirm that your `base`
schedule gives the same decision on all of them. A probe that disagrees with the real model measures your bug, not the
model.

## Logit lens through the model's own head
After each scheduled layer, take the state at the readout position, push it through the same final path the model
uses (stream unembedding and averaging if any, final norm, tied or untied head, soft-cap), log-softmax, and score the
labels with the serving rule. One forward pass gives the whole accuracy-by-depth curve. Also record the gold-vs-best-
other margin per layer: margins show trends before accuracy does.

## Zero-shot variants worth running in the same pass
- base (fidelity), dense (sparsity off), a loop of the read-only upper block x2 and x3, each upper layer duplicated in
  place, a middle block x2.
- Expect most zero-shot loops to lose accuracy. A variant within about 1 point of base is a candidate for a retrofit
  fine-tune; one that collapses is not.

## Label-restricted loss
- Left-pad so the readout position is the last index for every row; request only the last position's logits
  (`logits_to_keep=1` or equivalent). This turns a full-vocabulary memory problem into one row per example.
- Per label: `logsumexp` over its token variants, the same sets the serving rule takes a max over. Softmax over the
  item's labels, cross-entropy with the gold label.
- Keep data, base, steps and seed identical to the comparison run so only the objective changes.

## Controls
- Null fine-tune: same settings, data the model has already seen. Measures whether extra training alone moves
  anything.
- Seed rerun: same recipe, another seed. Gives the per-answer churn and the mean-accuracy noise.
- Flip statistics: count gains and losses separately and use a sign test. Look at the confidence margins of the items
  that flipped.

## Pitfalls seen in practice
- Full-vocabulary losses at large batch x length run out of memory on big-vocabulary models: use gradient accumulation,
  or the label-restricted loss.
- Writing large files directly to network filesystems can fail transiently ("Bad address"): write to node-local disk,
  then copy.
- Inference engines may not support every dtype for every architecture (for example a bf16/fp16 mismatch at load): run
  each precision variant so one failure does not end the job, and report the failure.
- Benchmarks built by another model can carry broken items (duplicate options, the answer not in the source, gold
  pointers to the wrong passage). Check with a strong-model judge reading the gold source before chasing a 1-point
  difference.
- Reorder or rewrite inputs with a parser validated on every row (labels recovered exactly, token counts unchanged)
  before spending GPU time on it.

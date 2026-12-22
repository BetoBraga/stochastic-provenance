# What the comparisons establish

## Semantics

Hold the prompt tokens, model revision, numerical policy, path identity, and sequence of sampling draws fixed. For a deterministic prefill under those conditions, reuse the prefix state and independently extend a path-local state. Inductively, if the conditional distributions and sampler agree while histories are equal, the same draw selects the same next token. The claim is conditional: shared mutable state, different kernels, different reductions, or different sampler rules can invalidate the premises.

The GPU validator compares serial batch-1 independent execution with batch-1 shared-prefill continuation. Report pathwise and token agreement, and compare logits, total variation and Jensen–Shannon divergence while histories are still coupled. Report a perturbation control alongside the ordinary comparison. No finite set of matching draws proves universal equality or cross-hardware determinism.

The offline fixture uses exact integer probability buckets and immutable tuple state. It checks the structure of the argument, the negative control and the logical count of prefills. It says nothing about GPU cache mutation, floating-point behavior, or runtime performance.

## Replay under reordering

For a binary sampler with threshold 8 out of 16, assign draw 3 to the left branch and draw 12 to the right. Execute the right branch first. Compare outputs **after** restoring logical path order.

| Draw assignment | Left | Right | Number of ones | Changed paths |
|---|---:|---:|---:|---:|
| Serial reference | 0 | 1 | 1 | 0 |
| Reordered, keyed by branch | 0 | 1 | 1 | 0 |
| Reordered, keyed by slot | 1 | 0 | 1 | 2 |

Run the [negative control](../tests/test_reference.py) with `python -m unittest discover -s tests -p test_reference.py -k slot_based -v`. This is a synthetic counterexample. The historical GPU control instead reused a single stream across branches.

### From a fixture to a serving experiment

A proposed experiment would cross cache hit versus recomputation with fixed versus permuted batch order. Keep the model, token IDs, positions, precision and sampler configuration fixed. At the first differing step, compare logits on the last common history and recover the draw assigned to each logical branch. Equal logits with different draws implicate event assignment. Different logits with equal draws call for a numerical or state audit. If both agree, inspect filtering, tie-breaking and stopping rules.

| Question | Primary source | What to record |
|---|---|---|
| Which prefix blocks survive storage pressure? | [IMPRESS, FAST 2025](https://www.usenix.org/conference/fast25/presentation/chen-weijian-impress) | Cache hits, eviction and recomputation |
| Does the engine preserve logits across schedules? | [Vosti, 2026 preprint](https://arxiv.org/abs/2609.38981) | First differing logit under matched histories |
| Can kernel selection change with batch composition? | [Detent, 2026 preprint](https://arxiv.org/abs/2611.10611) and [vLLM batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/) | Engine version, invariance mode, batch shape and kernel |
| Does response reuse preserve independence? | [Mnimi](https://arxiv.org/abs/2511.22118) | Draw identity and response reuse policy |

## Performance

Use paired timings for the same configuration and report latency, throughput, memory pressure, and failures. Preserve raw rows. Key by model, workload, trajectory multiplicity and repetition; never infer the number of trajectories from the number of NVML readings. Report near-memory-limit measurements separately from unconstrained ones. A time-saving observation under one runtime policy is not a portable speedup.

Do not substitute the legacy batch-shaped token check in the benchmark for the matched-shape semantic validator.

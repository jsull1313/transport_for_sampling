# Sampler Benchmark Summary

## Inventory

- Found samplers: `local_reflected_euler, projected_ula, mamla`
- Found datasets/configs:
  - `hard_parabola` -> `hard_parabola` with samplers `local_reflected_euler, projected_ula`
  - `hard_parabola_rare` -> `hard_parabola_rare` with samplers `local_reflected_euler, projected_ula`
  - `hard_saddle` -> `hard_saddle` with samplers `local_reflected_euler, projected_ula, mamla`
- Found proposal code: `defensive_gaussian, gaussian, gaussian_mixture`
- Missing pieces implemented for this benchmark:
  - implemented hard_parabola_rare problem config
  - added hard_saddle registry alias for the bounded saddle benchmark
  - promoted the common defensive proposal into the reusable proposal registry

## Exact Samplers Used

- `local_reflected_euler`
- `projected_ula`
- `mamla` on `hard_saddle` only; it is intentionally not applied to the unbounded parabola domains.

## Exact Datasets / Config Names Used

- `hard_parabola` -> registry problem `hard_parabola`
- `hard_parabola_rare` -> registry problem `hard_parabola_rare`
- `hard_saddle` -> registry problem `hard_saddle`

## Reference Target Construction

- All sampler W2 and proposal KL metrics use reference target samples drawn from each problem's `sample_target(...)` implementation.
- For the two parabola problems this is the exact hard-conditioned reference sampler in rotated coordinates.
- For the saddle problem this is the exact conditional sampler on the failure ellipse.

## Proposal Pipeline Used

- Common proposal for every sampler and every dataset: `defensive_gaussian` in state coordinates.
- Rule: fit one Gaussian to the cloud, build a broad Gaussian with covariance inflated by `4x`, then form the defensive mixture with mixing weight `0.05`.

## Repeated Runs

- Repetitions per dataset/sampler combination: `4`
- Budget points come from saved diagnostic times along each run; comparisons use wall-clock runtime and counted model-call budget, not raw step count.

## Interpretation

1. Best point-cloud convergence per unit cost in this benchmark: `local_reflected_euler`.
2. Best final failure-probability estimation per unit cost in this benchmark: `local_reflected_euler`.
3. Proposal KL tracks failure-probability accuracy only loosely (correlation `0.565`).
4. ESS tracks failure-estimation stability only imperfectly (correlation `0.336`).
5. There are visible gaps between sampler-only cloud quality and end-to-end estimator quality, which confirms that proposal quality can be the bottleneck even after the sampler cloud looks good.
6. Wall-clock and counted model-call budget mostly tell the same ranking story here, but the counted budget is helpful when projection or mirror-geometry overhead is very different across methods.
7. Recommended default hard-target method from this benchmark: `local_reflected_euler`.

## Caveats

- No empirical point-cloud KL was included because the current reliable direct comparison metric in the codebase is sliced W2.
- MAMLA is benchmarked only on the bounded saddle domain, consistent with its implementation restrictions in this project.
- The secondary budget axis is an aggregate counted-operation proxy built from the sampler/proposal `cost_*` counters; it is useful for fairness checks but should not be read as exact FLOP accounting.
- The `hard_saddle` slice in this bundle was rerun on 2026-04-14 with a longer horizon (`T = 0.3`) and nonzero MAMLA interior jitter (`0.08`) after the dedicated MAMLA sanity check.

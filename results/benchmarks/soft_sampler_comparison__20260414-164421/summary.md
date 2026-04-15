# Soft Sampler Benchmark Summary

## Inventory

- Found samplers: `penalized_langevin, aldi, aldi_gradient_free`
- Found datasets/configs:
  - `hard_parabola` -> `hard_parabola` with samplers `penalized_langevin, aldi, aldi_gradient_free`
  - `hard_parabola_rare` -> `hard_parabola_rare` with samplers `penalized_langevin, aldi, aldi_gradient_free`
  - `hard_saddle` -> `hard_saddle` with samplers `penalized_langevin, aldi, aldi_gradient_free`
- Found proposal code: `defensive_gaussian, gaussian, gaussian_mixture`
- Benchmark focus: proposal metrics only; sampler cloud metrics are intentionally not used as headline metrics for softened samplers

## Proposal Pipeline

- Common proposal for every method and every dataset: `defensive_gaussian` in state coordinates.
- Rule: fit one Gaussian to the soft-sampler cloud, inflate covariance by `4x` for the broad defense component, and mix with weight `0.05`.

## Repeated Runs

- Repetitions per dataset/sampler combination: `8`
- Budget points come from saved diagnostic times along each run; comparisons use end-to-end runtime and counted model-call budget.

## Interpretation

1. Best default soft sampler from this benchmark: `aldi_gradient_free`.
2. Proposal KL tracks failure-probability accuracy reasonably well (correlation `0.934`).
3. ESS tracks failure-estimation quality only imperfectly (correlation `0.440`).
4. The main comparisons here are proposal quality and rare-event estimation quality; empirical point-cloud W2 is intentionally not treated as a headline metric because the softened samplers do not target the same distribution.

## Caveats

- The sampler stage still records cloud-based diagnostics internally, but this benchmark intentionally emphasizes downstream proposal metrics.
- Method-specific step sizes and sampler parameters were chosen by a small validation sweep before the full repeated-run suite.

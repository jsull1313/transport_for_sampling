# Fairness Audit

- Proposal fitting is held fixed across methods via the shared defensive Gaussian pipeline.
- Hard-target figures use a shared hard-reference sample and a shared fixed projection set per benchmark.
- Soft-target sampler figures use the same hard reference plus method-specific soft references defined by each method's existing target law.
- Runtime curves are aggregated on common geometric runtime grids with per-seed interpolation.
- Budget curves use sampler model-call budgets derived from saved cost counters.
- No sampler algorithms or metric definitions were changed in this sweep harness.

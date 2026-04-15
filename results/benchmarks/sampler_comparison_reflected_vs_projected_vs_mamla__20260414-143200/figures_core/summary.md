# Core Benchmark Figure Summary

- Benchmark directory: `results/benchmarks/sampler_comparison_reflected_vs_projected_vs_mamla__20260414-143200`
- figures_core directory: `results/benchmarks/sampler_comparison_reflected_vs_projected_vs_mamla__20260414-143200/figures_core`
- Datasets: `hard_parabola, hard_parabola_rare, hard_saddle`
- Methods: `local_reflected_euler, projected_ula, mamla`

## Interpretation
1. Best point-cloud W2 per unit runtime: `local_reflected_euler`.
2. Best Pf error per unit runtime: `local_reflected_euler`.
3. Proposal KL tracks Pf accuracy only loosely (correlation `0.565`).
4. ESS tracks final estimator quality only imperfectly (correlation `0.336`).
5. The figure to treat as the main figure in the report is `core_summary_panel`.

## Skipped figures

- None

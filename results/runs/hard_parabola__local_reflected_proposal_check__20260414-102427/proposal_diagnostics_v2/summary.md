# Proposal Diagnostics V2

- Run directory: `/Users/johnsullivan/Desktop/transport_methods_for_sampling/results/runs/hard_parabola__local_reflected_proposal_check__20260414-102427`
- Tail fit window starts at `t = 0.4` with `31` saved snapshots and `155000` raw fit samples.
- Approximate IAT from saved trajectories: `x1 = 18.63`, `x2 = 18.70`, giving thinning stride `19` and approximate effective sample size `8290`.

## Decision Logic

- Increasing `n_fit` materially improves SNIS stability for the simpler families; the gain saturates well before the biggest fit sizes for most families.
- Thinning/decorrelation helps relative to contiguous tail blocks.
- Richer GMMs fit KL/W2 better but tend to produce worse SNIS stability, which points to proposal overfitting / objective mismatch rather than sampler failure.
- The sampler cloud itself is already good enough; the main bottleneck is proposal-family mismatch and undercoverage in high-weight regions, not lack of sampler convergence.
- Recommended default proposal going forward on this run: `defensive_lambda_0.05` based on median downstream SNIS behavior.

## Family Summary

| family | best_n_fit | best_abs_error | median_abs_error_at_best | median_ess_at_best | worst_case_max_weight | improves_with_more_fit_samples |
|---|---:|---:|---:|---:|---:|---:|
| defensive_lambda_0.01 | 2000 | 2.1620e-05 | 2.5309e-03 | 2.54 | 9.9833e-01 | 0 |
| defensive_lambda_0.05 | 500 | 5.0195e-06 | 8.7103e-04 | 2.16 | 9.9864e-01 | 0 |
| defensive_lambda_0.10 | 500 | 1.0062e-05 | 8.2536e-04 | 2.69 | 9.9728e-01 | 0 |
| gmm2 | 250 | 2.5585e-03 | 4.4974e-02 | 6.47 | 9.5427e-01 | 1 |
| gmm2_floor | 500 | 6.3818e-03 | 4.3361e-02 | 14.95 | 8.5000e-01 | 1 |
| gmm4 | 2000 | 4.1292e-03 | 1.0301e-01 | 8.49 | 9.7302e-01 | 1 |
| gmm4_floor | 500 | 6.4922e-04 | 4.5778e-02 | 9.77 | 9.8169e-01 | 1 |
| inflated_gaussian | 500 | 1.7852e-04 | 1.6695e-03 | 2.45 | 9.7292e-01 | 0 |
| single_gaussian | 500 | 1.9217e-03 | 1.3322e-02 | 3.01 | 9.4539e-01 | 0 |

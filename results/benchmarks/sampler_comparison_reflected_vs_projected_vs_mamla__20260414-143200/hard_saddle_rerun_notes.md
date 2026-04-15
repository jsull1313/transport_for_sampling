# Hard-Saddle Rerun Notes

- Benchmark bundle updated in place: `/Users/johnsullivan/Desktop/transport_methods_for_sampling/results/benchmarks/sampler_comparison_reflected_vs_projected_vs_mamla__20260414-143200`
- Reran only the `hard_saddle` slice.
- Samplers rerun: `local_reflected_euler`, `projected_ula`, `mamla`.
- Shared hard-saddle rerun settings: `step_size = 1e-4`, `T = 0.3`, `save_time = 0.01`, `num_particles = 64`.
- MAMLA-specific change: `initial_jitter = 0.08`.
- Proposal pipeline unchanged: `defensive_gaussian` with `mixing_weight = 0.05` and `broad_inflation = 4.0`.

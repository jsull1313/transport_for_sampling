# MAMLA and sampler-similarity debug report

- Benchmark directory inspected: `results/benchmarks/sampler_comparison_reflected_vs_projected_vs_mamla__20260414-143200`
- Debug output directory: `results/debug/mamla_and_sampler_similarity_check__20260414-160222`

## A. MAMLA sanity check

### Code path

- Main implementation: `transport_sampling/samplers/mamla.py`.
- Bounded-domain barrier geometry for the saddle benchmark: `transport_sampling/problems/hyperbolic_saddle.py`.

### Actual update rule in code

- Proposal mirror step:
  - `Hx = hess_phi(x)` then `proposal_mirror = grad_phi(x) - h * grad_U(x) + sqrt(2h) * chol(Hx) * xi`.
- Inverse mirror map:
  - solve `grad_phi(z) = proposal_mirror` with damped Newton and strict-interior backtracking; reject if the solve fails.
- Acceptance ratio:
  - `log alpha = log_prior(z) + log p_z(x) - log_prior(x) - log p_x(z)` using the exact mirror proposal density.
- Domain handling:
  - no projection or clipping in the MAMLA proposal itself; proposals must stay in the strict interior through the inverse mirror-map solve.

### Proposal-density / acceptance consistency

- Numerical antisymmetry check of the implemented MH log-ratio gave max `|log alpha(x,z) + log alpha(z,x)| = 1.164e-10` and median `0.000e+00`.
- This supports that the acceptance ratio is implemented consistently with the proposal density.

### Acceptance on the current benchmark

- Mean saved-step acceptance rate across the current hard-saddle benchmark runs: `0.936`.
- Mean saved-step mean accept probability: `0.938`.
- Mean inverse-map failures per saved step: `3.625` out of 64 particles.
- So MAMLA is not failing because the acceptance rate collapsed; it is accepting a large majority of proposals.

### Reference-target sanity experiment

- I ran a longer bounded-domain sanity check on `hard_saddle` using the same MAMLA implementation but with 4 independently jittered interior starts, `h = 1e-4`, 20,000 steps per chain, 5,000 burn-in, and thinning 10.
- Combined retained sample count: `6000`.
- Long-run mean acceptance rate: `0.937`.
- Long-run empirical mean error norm vs exact conditional reference: `0.1030`.
- Long-run covariance Frobenius error vs reference: `0.0205`.
- Long-run point-cloud sliced W2 vs reference: `0.1005`.

### Interpretation of MAMLA

- The benchmark final MAMLA clouds are far from reference under the current benchmark budget; representative final-cloud W2 values are summarized in `mamla_benchmark_final_cloud_stats.csv`.
- But the longer sanity run is much closer to the exact conditional target, and the acceptance-ratio consistency check passed.
- Most likely issue: **benchmark tuning / initialization**, not a fundamental stationary-law bug. The benchmark initializes MAMLA with initial_jitter = 0.0, so all particles start exactly at the ellipse center, and only runs to T = 0.1 with h = 1e-4.
- Additional reporting issue: the benchmark aggregation script only carried a reduced sampler metric subset into the benchmark CSVs, so MAMLA acceptance diagnostics were omitted there even though they were present in the per-run `sample_metrics.npz` files.

## B. Why projected_ula and local_reflected_euler are so similar

### Update rules side by side

- `projected_ula`: same unconstrained Langevin proposal, then Euclidean projection of any outside proposal back into `F`.
- `local_reflected_euler`: same unconstrained Langevin proposal, but if the proposal exits `F`, find the first boundary hit and reflect the overshoot across the tangent half-space.
- So the two methods are exactly identical until a proposal leaves the domain.

### Boundary-correction frequency on the parabola benchmarks

- On `hard_parabola`, the saved benchmark runs had mean local-reflection rate `0.0362` and mean projection rate `0.0688`.
- From the original per-run sampler diagnostics, local reflection occurred about `0.0403` in the coupled run and projection about `0.0705`.
- On `hard_parabola_rare`, the saved benchmark runs had mean local-reflection rate `0.0459` and mean projection rate `0.0770`.
- In the matched-noise coupled run on `hard_parabola_rare`, local reflection was `0.0445` and projection was `0.0777`.
- So both methods spend most steps doing the same unconstrained Langevin move and only differ on a minority of proposals.

### How different are the actual boundary corrections?

- On identical outside proposals from `hard_parabola`, the mean distance between the projected point and the locally reflected point was `9.8756e-03`.
- On identical outside proposals from `hard_parabola_rare`, the mean distance between the two corrected points was `9.6276e-03`.
- That is very small relative to the ambient cloud scale, which explains why the two samplers look nearly the same in W2 and downstream proposal quality.

### Coupled same-noise trajectory check

- In the matched-noise coupled experiment on `hard_parabola`, the final mean pairwise particle distance between the two samplers was `8.9340e-03` and only `1.000` of particles differed by more than `1e-6` at the end.
- On `hard_parabola_rare`, the final mean pairwise distance was `9.1410e-03` and the fraction above `1e-6` was `1.000`.
- This shows the two implementations are not literally identical, but under the current small-step parabola regime they stay extremely close when driven by the same noise.

### Same RNG seeds / same implementation / same evaluation noise?

- They are **not** the same implementation: `projected_ula` and `local_reflected_euler` live in different files and use different correction operators.
- They were **not** benchmarked with the same sampler-stage seed; the benchmark seed formula depends on the sampler name.
- However, The benchmark uses a shared defensive Gaussian proposal pipeline and the proposal metric seed depends on repetition but not sampler, so proposal-evaluation randomness is shared across methods within a dataset/repetition.
- So synchronized spikes/dips in proposal ESS or Pf error can come partly from the shared proposal/SNIS evaluation randomness, not just from similar sampler clouds.

## Direct answers

1. **Is MAMLA working properly?**
   - Mostly yes in the sense that the proposal density / MH ratio are internally consistent and a longer bounded-domain sanity run moves much closer to the exact target.
2. **If not, what is the most likely bug or issue?**
   - I do not see evidence of a primary stationary-law bug. The main issue is the benchmark setup: zero-jitter initialization at the ellipse center plus a short horizon makes MAMLA look much worse than it should on `hard_saddle`. A secondary issue is that the benchmark aggregation dropped the MAMLA acceptance diagnostics from the top-level benchmark CSVs.
3. **Why are projected_ula and local_reflected_euler so similar?**
   - Because they share the same unconstrained proposal, the boundary is hit only on a small minority of steps, and when it is hit the projection and local reflection corrections are numerically very close at the benchmark step size.
4. **Are they genuinely different methods here, or nearly the same under these conditions?**
   - They are genuinely different implementations, but under the current parabola benchmark conditions they behave nearly the same in practice.
5. **Should MAMLA be excluded from the benchmark until fixed?**
   - I would not exclude it because of an implementation bug, but I would exclude or relabel the current MAMLA benchmark result until it is rerun with a fairer initialization / mixing budget on `hard_saddle`.
6. **Should projected_ula and local_reflected_euler both be kept, or are they redundant on these datasets?**
   - On the current parabola datasets they are close enough to be near-redundant empirically. I would keep both in the codebase, but for the current paper-style benchmark I would either keep one as the main hard-target parabola baseline or explicitly note that they collapse to nearly the same behavior at this step size.

## Likely code locations to cite

- MAMLA proposal density and MH ratio: `transport_sampling/samplers/mamla.py`.
- MAMLA strict-interior barrier for the bounded saddle: `transport_sampling/problems/hyperbolic_saddle.py`.
- Projected ULA correction: `transport_sampling/samplers/projected_ula.py`.
- Local reflected Euler correction and boundary-hit solve: `transport_sampling/samplers/local_reflected_euler.py`.
- Benchmark seed split showing sampler seeds differ but proposal evaluation seeds are shared by repetition: `transport_sampling/benchmarking.py`.

## Saved artifacts

- `mamla_acceptance_trace.png`
- `mamla_reference_sanity.png`
- `sampler_similarity_hard_parabola.png`
- `sampler_similarity_hard_parabola_rare.png`
- `mamla_benchmark_trace.csv`
- `mamla_benchmark_final_cloud_stats.csv`
- `coupled_similarity_hard_parabola.csv`
- `coupled_similarity_hard_parabola_rare.csv`


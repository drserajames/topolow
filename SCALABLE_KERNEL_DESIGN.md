# Scope: Scalable O(E + N·k) Embedding Kernel

Status: design / scoping. No implementation yet. Branch: `topolow-speed`.

## 0. Scope tiers (matrix size)

`N` = dimension of the square dissimilarity matrix = `|antigens ∪ sera|`
([data_preprocessing.R:202](R/data_preprocessing.R)), i.e. **antigens + sera
combined**, roughly 2× the antigen count. Memory of one dense N×N double matrix:
N=2k → 32MB, N=10k → 800MB, N=200k → 320GB.

- **Tier 1 — scalable kernel (this doc).** Removes O(N²) *compute* per
  iteration. Covers the usual case (1000s of antigens, matrix ≤ ~10k) where O(N²)
  *memory* is still tolerable. ~1–2 days.
- **Tier 2 — sparse-native pipeline (separate project).** Required for the
  exceptional 10⁴–10⁵ antigen range. The R pipeline currently allocates several
  dense N×N matrices ([core.R:272,345,346,383,429-436,474](R/core.R)) and returns
  a dense `est_distances`; at matrix N≈200k that is hundreds of GB — the input
  cannot even be passed as a base-R matrix. Tier 2 = sparse/long-format input,
  edge-list-native preprocessing (never materialize N×N), and a return contract
  that drops dense `est_distances` (positions + on-demand distance queries). This
  is where "don't build the full distance matrix" becomes mandatory for *memory*,
  not the ~1% speed. Larger effort; gate on whether 100k is a real near-term
  target. **Out of scope here.**

## 1. Problem & goal

The exact kernel `optimize_layout_exact_cpp` ([src/optimization.cpp:109](src/optimization.cpp))
costs **O(N²) per iteration** because every node pair — including the
~N² *unmeasured* pairs — contributes a repulsive force. For topolow's target
data (sparse, >95% missing antigenic matrices) the measured edges E are a tiny
fraction of N², yet repulsion is still all-pairs. This caps practical N and is
the ~99% cost center confirmed by profiling.

The file header already *documents* an `optimize_layout_cpp` with **O(E + N·k)**
complexity ("Decoupled Two-Phase: Phase 1 edges, Phase 2 node-centric
sampling"), but the function does not exist. This scopes building it.

**Goal:** a second kernel that drops per-iteration cost from O(N²) to O(E + N·k)
and per-call memory from O(N²) to O(E + N·dim), producing maps statistically
equivalent to the exact kernel on data where both are feasible, and making
large N (≫ a few thousand) feasible *at all*.

### Success criteria
- **Speed:** ≥10× faster per iteration than exact at N=2000, sparse; crossover
  with exact identified and documented.
- **Memory:** no N×N allocation on the scalable path.
- **Fidelity:** on datasets where exact is feasible (N ≤ ~500), scalable vs
  exact maps align under Procrustes with low residual, and pooled
  MAE / `Holdout_MAE` agree within **~1% relative**. Precedent: the package's own
  old-vs-new equivalence test uses `tolerance = 1e-2` on `mae` and
  `est_distances` ([test-deprecated.R:66](tests/testthat/test-deprecated.R)).
  NB: that test compares two *exact* seeded reimplementations, so it can demand
  1% *elementwise* on `est_distances`; a stochastic approximation will not meet
  elementwise — gate scalable on **pooled MAE within ~1% + whole-map Procrustes**,
  not elementwise distances. Secondary reference: the optimizer's own
  `relative_epsilon` noise floor is 1e-3 (search) → 1e-4 (default) → 1e-6 (final),
  suggesting the final embedding may stay on exact. This is the make-or-break gate.
- **Reproducibility:** seedable; identical output for identical seed.
- **No regression:** exact remains the default; existing callers unchanged.

## 2. Algorithm

Per iteration, replace the single shuffled all-pairs loop with two phases,
keeping Gauss-Seidel (immediate) updates and the existing cooling
(`k *= 1 - cooling_rate`; `c_repulsion` constant).

### Phase 1 — Edges (exact, O(E))
Iterate the measured edges (`edge_i/edge_j/edge_dist/edge_thresh`, already built
in R) in shuffled order. For each, apply **exactly** the exact kernel's measured
logic ([optimization.cpp:226-267](src/optimization.cpp)):
- threshold 0: spring toward target
- threshold ±1: spring if constraint violated, else measured-repulsion
Same force constants and `4·deg + k` / `deg` normalizations. This phase is bit-
for-bit identical to exact for measured pairs.

### Phase 2 — Non-edge repulsion via node-centric negative sampling (O(N·k))
For each node `i`, draw `k` partners `j` uniformly at random (excluding self;
optionally excluding measured edges — see below). Apply repulsion to **i only**
(node-centric; `j` gets its turn when its own index is processed):

```
d        = dist(i, j) + 0.01
f        = c_repulsion / (2 · d³) · (x_j − x_i)
x_i     -= s_i · f / (deg_i + 1)
```

**Repulsion scaling (critical).** Exact applies repulsion from all
`(N−1−deg_i)` non-edge partners; sampling uses only `k`. To make the
*expected* per-iteration repulsion on `i` match exact, scale each sample by

```
s_i = (N − 1 − deg_i) / k
```

This is what keeps `c_repulsion` on the **same scale** as the exact kernel, so
parameters found by the search transfer between kernels and a user switching
kernels gets a comparable map. Without it, repulsion is under-counted by ~k/N
and points collapse. Trade-off: variance ∝ s_i; mitigated by `k` in ~10–20 and
averaging over iterations. `k` becomes a tunable (default TBD by validation).

**Sampled-pair-is-an-edge collision.** A uniform sample may hit a measured edge
(prob ≈ E/N², negligible when sparse) → double force with Phase 1. Optional
O(E)-memory `std::unordered_set` of packed `i*N+j` to skip; default on for
correctness, cheap. (The dense `has_measurement` lookup the exact kernel uses is
deliberately *not* built here — it would reintroduce O(N²) memory.)

### Reuse
- Convergence/MAE: `compute_error_vectorized` is already edge-only (O(E)) —
  reused unchanged ([optimization.cpp:54](src/optimization.cpp)).
- Best-state tracking, three-way convergence classification, interrupts,
  finiteness checks: lifted verbatim from the exact kernel.

### Alternative considered: Barnes-Hut
A quadtree/octree gives O(N log N) repulsion with deterministic, bounded error
(BH-tSNE / ForceAtlas2). Maps are 2–4D in practice, so it is viable and more
accurate than sampling. **Rejected as primary** because: (a) tree rebuild each
iteration + θ-traversal is markedly more code; (b) it degrades as 2^dim per node
and topolow permits higher dims; (c) negative sampling is dimension-agnostic and
matches the documented intent. Keep BH as a future option for fixed low-dim.

## 3. C++ signature

```cpp
// [[Rcpp::export]]
List optimize_layout_scalable_cpp(
    NumericMatrix initial_positions,
    const IntegerVector& degrees,
    const IntegerVector& edge_i, const IntegerVector& edge_j,
    const NumericVector& edge_dist, const IntegerVector& edge_thresh,
    int n_iter, double k0, double cooling_rate, double c_repulsion,
    double relative_epsilon, int convergence_window, int convergence_check_freq,
    int neg_samples,          // k
    bool skip_edge_collisions,// default true
    int seed,                 // <0 => nondeterministic
    bool verbose);
```

Note: **no `dissimilarity_matrix` / `threshold_matrix`** args — the dense N×N
inputs the exact kernel needs are not constructed on this path. Return list
identical to exact (`positions, converged, iterations, final_mae, final_k`).

## 4. R integration ([R/core.R:438](R/core.R))

1. Add `method = c("auto","exact","scalable")` and `neg_samples`, `seed` to
   `euclidean_embedding`.
2. **Skip the dense build** ([core.R:426-436](R/core.R)) on the scalable path —
   `distances_dense` / `threshold_dense` are exact-only. This alone removes two
   O(N²) allocations per call.
3. Branch the call site between the two kernels; set `method_name` accordingly.
4. `"auto"`: choose scalable when `N` is large *and* data is sparse
   (e.g. `N > 1000 && density < 0.2`), else exact. Thresholds set during
   validation. Dense or small data always uses exact (sampling approximates
   poorly when non-edges are few).
5. Plumb `seed` through (also fixes the existing `std::random_device`
   non-reproducibility in the exact kernel — see Risks).

Everything downstream (`est_distances`, post-processing, return object) is
unchanged. `likelihood_function` and `Euclidify` inherit `method="auto"`.

## 5. Validation plan (gates merge)

1. **Equivalence harness** (new test): on synthetic + `h3n2`/`hiv` matrices with
   N ≤ 500, run exact and scalable at matched params; align with
   `vegan::procrustes` (already a dependency). Assert Procrustes RMSD below
   tolerance and per-edge MAE within ~5% relative.
2. **CV equivalence:** run `likelihood_function` under both kernels; assert
   pooled `Holdout_MAE` and `NLL` agree within tolerance — guards the parameter-
   selection landscape.
3. **`k` / scaling sweep:** tune default `neg_samples` (candidates 5/10/20) as
   the smallest k meeting the fidelity gate; confirm the `s_i` scaling keeps
   optimal `c_repulsion` aligned between kernels.
4. **Scaling benchmark:** time per iteration for N ∈ {500,1000,2000,5000},
   density ~0.05; report crossover and the speed/memory curves.
5. **Reproducibility:** identical results for fixed seed; variance across seeds
   within fidelity tolerance.

## 5a. Phase A/B results (implemented on branch `topolow-speed`)

Implemented: `optimize_layout_scalable_cpp` ([src/optimization.cpp](src/optimization.cpp)),
wired into `euclidean_embedding` via `method=c("exact","scalable")`, `neg_samples`,
`seed` (opt-in; default exact). Scalable path skips the dense N×N build. Validated
with `validate_scalable.R` / `validate_bestof.R` (scratch, not shipped).

**Speed — confirmed, the core win.** Sparse (95% missing), 200 iters, 3D:

| matrix n | exact | scalable | speedup |
|---|---|---|---|
| 250 | 0.89s | 0.20s | 4.5× |
| 500 | 3.60s | 0.51s | 7.0× |
| 1000 | 14.96s | 1.39s | 10.7× |
| 2000 | 64.56s | 5.14s | 12.6× |

Speedup grows with n (O(N²) vs O(E+N·k)), as designed. Scalable is reproducible
for a fixed seed.

**Equivalence — the 1% gate is not attainable, and not because of the kernel.**
The *exact* algorithm's own run-to-run MAE coefficient of variation is **10–67%**
(matched init; it also ignores seeds, using `std::random_device`). The embedding
is genuinely multimodal at high missingness, so there is no stable "exact answer"
to be 1%-equivalent to. Findings (synthetic, 20 reps paired + best-of-M):
- Per-run paired difference (scalable−exact)/exact: median **near zero or slightly
  negative** (scalable fits as well or better); mean is dominated by heavy tails.
  No systematic bias → the `s_i=(N−1−deg)/k` scaling is calibrated.
- Best-of-M restarts (operational usage): scalable vs exact within ±~12%, sign
  varies with case (scalable better at n=500, worse at n=120/censored). Not 1%.
- `neg_samples` 5–40: no clear monotonic effect through the noise; 10–20 fine.

**Conclusion:** scalable produces maps of **comparable quality (~±10%, no
systematic bias) at 4–13× speed**. Strict 1% equivalence is impossible against a
reference with 10–67% intrinsic variance. Decision deferred to author (see §8):
acceptable as-is, or restrict scalable to the CV/search stages and keep the final
embedding (relative_epsilon=1e-6) on exact.

**Real-data validation (H3N2, n=285, 91.6% missing, ndim=5) — reassuring.**
The synthetic-data alarm did NOT carry over to real antigenic data:
- Exact-kernel MAE is **highly stable**: CV ~0–1% across 20 seeds (vs 10–67%
  synthetic). Real antigenic data has genuine low-dimensional structure, so the
  spring system is well-conditioned; the synthetic case (random Gaussian points,
  heavy distance noise, no clean low-D structure) was pathologically multimodal.
- **Scalable ≈ exact on real data:** paired median relative MAE = **−0.4%**
  (scalable marginally better, 7/12 reps), comfortably inside the 1% bar.
- Map geometry: Procrustes RMSD vs best ~1–2 (dist range 0–9.3); initialization
  contributes a little more map variation than the shuffle, but MAE/fit is stable.
- Timing: 3.7× at n=285 (grows with N).

Revised takeaways: on real data the **1% equivalence gate is met**, and the
"not robust to seed / needs best-of-N" concern is **much weaker** — single-run
MAE is stable. Best-of-N and map alignment still help for precise *coordinate*
interpretation (RMSD ~1–2), but are not needed for MAE robustness. The high
exact-kernel variance is a property of degenerate/low-structure inputs, not real
antigenic data. Params here were untuned (k0=2, cooling=0.005, c_rep=0.02);
worth re-confirming with search-tuned params and on `hiv_titers`.

## 5b. HIV validation + search-path wiring

**HIV (`hiv_titers`, n=3437, 98.2% missing, censored, ndim=5):**
- **Timing: 51× speedup** (120 iters: exact 131s → scalable 2.57s). At this scale
  the O(N²) vs O(E+N·k) gap is dramatic — this is the regime the kernel is for.
- Both kernels extremely stable: MAE CV ~0.1–0.2% across seeds.
- Equivalence: paired median rel = **+3.5%** (scalable slightly *worse*, 0/4 reps
  better) — just outside the 1% bar, vs −0.4% on H3N2. Likely the very high
  sparsity: each node has ~3400 non-edge partners approximated by 20 samples
  (scale ~170×), so repulsion is noisier. Increasing `neg_samples` (e.g. 40) is
  the obvious knob and would still be ~25× faster. **Open: does this constant
  ~3.5% bias change parameter *selection*?** — answered by the end-to-end test
  (§5c), since selection depends on the argmin, not absolute MAE.

**Search-path wiring (done).** `method`/`neg_samples` now thread through
`Euclidify(search_method=, neg_samples=)` → `initial_parameter_optimization` /
`run_adaptive_sampling` → `adaptive_MC_sampling` → `likelihood_function` → per-fold
`euclidean_embedding` (incl. all `clusterExport` lists). Default `"exact"` (opt-in,
no behavior change). **The final embedding always uses the exact kernel** — the
clean split: approximate the ~4000 throwaway CV fits, keep the deliverable exact.

## 5c. End-to-end results (Euclidify, exact-search vs scalable-search)

H3N2 (n=285), n_initial=20, n_adaptive=30, folds=10, same seed:

| | exact-search | scalable-search |
|---|---|---|
| total time | 238.1s | 84.6s (**2.8×**) |
| selected ndim | 7 | 9 |
| selected k0 | 10.26 | 8.40 |
| selected cooling | 0.0089 | 0.0026 |
| selected c_repulsion | 0.0066 | 0.0133 |
| **final-map MAE** (both exact kernel) | **0.5268** | **0.5289** (+0.4%) |

Headline: the **final map is equally good (+0.4% MAE)** via scalable-search, at
2.8× (n=285; far more at HIV scale). But the **selected parameters differ**, incl.
ndim 7 vs 9. Likely a genuinely **flat parameter–MAE landscape** (very different
param sets → near-identical fit), so the argmin is ill-determined regardless of
kernel — not necessarily an approximation defect. **Control needed:** exact-search
run-to-run selection variability, since the search itself is stochastic
(unseeded folds). If exact also wanders in ndim across seeds, 7-vs-9 is search
noise; if exact is stable, the approximation is shifting selection. ndim is
scientifically interpreted, so this matters and is flagged pending the control.

## 5d. Control: parameter-selection variability (resolves the ndim flag)

Exact- and scalable-search each run at 3 seeds (H3N2, n=285):

| method | ndim (s42/43/44) | k0 range | final-MAE range |
|---|---|---|---|
| exact | 9 / 7 / 7 | 7.1–35.6 | 0.5287–0.5316 |
| scalable | 6 / 5 / 9 | 6.4–29.6 | 0.5246–0.5378 |

**Exact-search is itself unstable in selected parameters** (ndim 7–9, k0 7–36
across 3 seeds) while final MAE stays ~constant. Scalable behaves the same:
noisy params, stable MAE overlapping exact's (and it hit the single best, 0.5246).
So the end-to-end 7-vs-9 ndim difference (§5c) is **intrinsic search noise on a
flat parameter–MAE landscape, NOT an approximation defect.** Scalable is
equivalent to exact in the only stable quantity — final-map quality.
Implications: (a) don't benchmark "selected ndim/params" as if stable for either
kernel; benchmark final-map MAE/quality; (b) fix a `seed` (§ reproducibility) to
pin the otherwise-noisy selection for repeatable benchmarks.

## 5e. Reproducible search (done)

`Euclidify(seed=)` seeds an L'Ecuyer-CMRG stream so LHS sampling, CV fold draws,
random inits and the C++ kernel seeds are all deterministic; parallel workers get
reproducible streams (`mclapply` inherits the kind; `parLapply` clusters call
`clusterSetRNGStream` when L'Ecuyer is active). Caller RNG state/kind restored on
exit. Verified: two full `Euclidify` runs at a fixed seed give bit-identical
selected params and final MAE (fixed seed + fixed core count).

## 5f. neg_samples sweep → default 10

Per-embedding MAE vs exact, and speedup, at matched init:

| neg | H3N2 rel% (spdup) | HIV rel% (spdup) |
|---|---|---|
| 5 | −0.10% (6×) | +4.10% (52×) |
| 10 | −0.05% (5×) | +3.71% (36×) |
| 20 | −0.01% (4×) | +3.91% (27×) |
| 40 | +0.15% (2×) | +3.09% (25×) |
| 80 | +0.02% (1×) | +3.00% (17×) |
| 160 | — | +2.86% (13×) |

Findings: (1) On moderate sparsity (H3N2) any neg≥5 is within ±0.15% — perfectly
equivalent. (2) On extreme sparsity (HIV, 98.2% missing, censored) there is a
**structural ~3% bias that does NOT close with more samples** (4.1%→2.9% from
neg 5→160) — it is not sampling variance, so cranking neg only costs speed.
Default set to **10**: ~0% on moderate data, captures the easy part of the HIV
improvement, still 36× there. The residual extreme-sparsity bias affects only the
throwaway CV-fold fits during search; the **final map is always exact** and the
end-to-end test (§5c) confirmed final MAE within +0.4% — so the deliverable is
unaffected. Documented as a known limitation.

## 5g. Cross-dataset summary + merge-readiness

Equivalence at the real tuned operating point, across three bundled datasets
(paired, matched init; HIV from §5b):

| dataset | n | sparsity | scalable vs exact | speedup |
|---|---|---|---|---|
| DENV | 83 | 78% | +0.21% | 1.1× |
| H3N2 | 285 | 92% | −0.4% | 2.8–3.7× |
| HIV | 3437 | 98% | +3.5% | 51× |

Equivalence <0.5% except at extreme sparsity (HIV); per-embedding speedup grows
with n. End-to-end DENV: exact-search 21s vs scalable 19s (n too small to gain).

**Merge-readiness status (branch `topolow-speed`):**
- [x] Scalable kernel, opt-in (`method=`), final embedding always exact
- [x] Search-path wiring (`Euclidify(search_method=, neg_samples=)`)
- [x] Seed support on both kernels; reproducible single embedding and full search
      (`Euclidify(seed=)`, L'Ecuyer streams)
- [x] `neg_samples` default 10 from sweep; extreme-sparsity bias characterized
- [x] Tests (`tests/testthat/test-scalable-kernel.R`); existing suite green
- [x] `R CMD check`: 0 WARNINGs, 3 pre-existing NOTEs (unrelated)
- [x] Validated on 3 real datasets at tuned operating point
- [ ] Pre-existing cleanup (out of scope): unused Imports `Matrix`/`methods`,
      `velocity_magnitude` global binding, `.Rapp.history` hidden file
- [ ] Optional future: `auto` method selection; tune `neg_samples` for the
      extreme-sparsity regime; L'Ecuyer note for cross-platform parLapply

## 6. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Sampling variance perturbs maps / shifts optimal `c_repulsion` | Expectation-matched `s_i` scaling; tune `k`; gate on Procrustes + CV equivalence before enabling in `auto` |
| Approx changes which params the search selects | CV-equivalence gate (#2); keep exact as default; `auto` only switches on large+sparse |
| Gauss-Seidel asymmetry not replicated (one-sided node updates) | Balanced in expectation over a full sweep (every node samples); validated empirically |
| Dense data → poor approximation | `auto` excludes dense/small; document |
| RNG reproducibility (exact already uses `random_device`, ignores `set.seed`) | Add `seed` to both kernels; thread a default from R's RNG state |
| Sampled pair collides with an edge | `skip_edge_collisions` via O(E) hash set, default on |

## 7. Effort & phasing

~1–2 days including validation.

- **A. Kernel + opt-in wiring** (~½ day): `optimize_layout_scalable_cpp`
  (~150 lines, reuses exact helpers), R branch behind explicit
  `method="scalable"`, seed plumbing, `compileAttributes`.
- **B. Validation + tuning** (~½–1 day): harness #1–#5, set default `k`, confirm
  parameter transfer. **This is the gate.**
- **C. Auto-selection + docs + tests** (~½ day): density/N heuristic, roxygen,
  NEWS, testthat. Only flip `auto` to ever pick scalable once B passes.

## 8. Decisions (resolved) & open questions

Resolved:
- **Fidelity tolerance:** pooled MAE within ~1% (per `test-deprecated.R`
  precedent) + whole-map Procrustes. See §1.
- **N definition / range:** antigens+sera combined; usual matrix ≤ ~10k (Tier 1
  territory), exceptional up to ~200k (needs Tier 2, §0).
- **Selection policy:** opt-in (`method="scalable"`) for one release; enable
  `auto` only after the fidelity gate passes. Where exact is infeasible to
  allocate, scalable is forced (auto) or a clear error directs the user.

Open:
- Is 100k antigens a real near-term target (→ schedule Tier 2 now) or
  aspirational (→ Tier 1 now, Tier 2 later)?
- For the final embedding (relative_epsilon 1e-6), stay on exact or allow
  scalable? (lean: exact while N permits.)

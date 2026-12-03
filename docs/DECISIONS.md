# Design decisions log

Every algorithm or design choice gets an entry: **what**, **why**, **complexity**, **alternatives**.

---

## Decision 1 — A hand-designed steering controller written into the network weights
- **What:** `src/controller.py` builds a chromosome in which one hidden neuron per layer forms a "wire"
  from the input `angle_to_target/pi` to the steering output (Hard-Tanh activations are the identity on
  [-1, 1]; output gain 4). The rover therefore turns by exactly the angle error, at most 45° per step.
  All convolution weights are 0. The mode output is a constant positive bias (greedy morphing).
- **Why:** a random network (or the official example, f = 7.985) wanders; reaching the sample at all is
  the first requirement of the objective. With this controller and plain all-ones masks the rover
  reaches **all 30 samples**: f = **2.686**.
- **Complexity:** building the chromosome O(n), n = 19 133. One evaluation of all scenarios
  O(S · T · c): S = 30 scenarios, T ≤ 500 steps, c = cost of one forward pass (≈ 1.5·10^5 multiply-adds,
  dominated by the 8 convolution filters on the 89×89 view).
- **Alternatives rejected:** learning the steering from scratch with an evolutionary algorithm over all
  19 133 genes — the useful behaviour lives in ~4 genes, a blind search would almost never find it.

## Decision 2 — Parallel evaluation on a subset or all scenarios
- **What:** `src/evaluate.py` sends each scenario to a pool of worker processes (each loads the maps once,
  1 torch thread each). It also allows scoring a subset of scenarios.
- **Why:** the official `udp.fitness` takes ~29 s per chromosome on this laptop; the pool takes ~9 s on 8
  logical cores. The score is computed with the official `run_single_scenario`, so it is exact.
- **Complexity:** the same work O(S · T · c), divided over W workers (wall time ≈ S/W · T · c).

## Decision 3 — Velocity k-means: designing the 4 forms by clustering the terrain
- **What:** `src/masks.py` collects ~12 000 terrain patches (11×11, rotated to the heading) along the
  straight paths of the 30 scenarios and clusters them into 4 groups. It is Lloyd's k-means algorithm
  with the official velocity function V in place of the Euclidean distance: assign every patch to the
  form with the highest V; move every form to the mean of its patches; k-means++ seeding; 10 restarts.
  The objective is the surrogate travel time  C = mean_patches 1 / max_i V(F_i, P).
  A (1+1)-ES with the 1/5 success rule then optimises C directly (k-means optimises it only indirectly).
- **Why:** a form moves fast on terrain that looks like it, so the best forms are "typical terrains".
  Masks: all-ones C = 2.563 → k-means C = 1.464 → ES C = 1.458.
  Official fitness: **2.686 → 2.228 → 2.207**.
- **Our modification:** the mean update is not guaranteed to lower C (V is not a squared distance; a test
  on random data showed C rising), so our variant keeps the best forms seen over the iterations.
- **Complexity:** one cost evaluation O(k · N · 121) with k = 4 forms and N patches; k-means
  O(R · I · k · N · 121) for R restarts and I ≤ 50 iterations; space O(k · N). Seconds instead of hours,
  because no simulation is needed.
- **Alternatives rejected:** optimising the 484 mask genes with the official simulator only — each
  evaluation costs 9 s, so even 1 000 evaluations would take 2.5 h.

## Decision 4 — A fast 1-D simulator, a morph threshold, and search on top of it
- **What:** a diagnosis of single runs showed the rover spends most of its time in a *wrong* form:
  mean 1/v used = 3.13 while the best form would give 1.38 (map 1, scenario 1, ~30 morphs). Every morph
  locks the form for 8 steps (cooldown) while the terrain keeps changing. Our k-means cost ignored this.
  1. `src/fastsim.py` replays the official morph/cooldown/velocity rules along the straight segment from
     landing site to sample, using terrain patches pre-computed every pixel ("tracks").
  2. The controller gets a second wire: `out[0] = 10 (theta - efficiency_prev)`, i.e. morph only when the
     current form is slower than theta (theta = 1 is the old greedy policy).
  3. The 484 mask genes + theta are optimised on the fast simulator with our (1+1)-ES and GA
     (`src/optimizers.py`), then validated with the official simulator.
- **Why:** fast simulator vs official on the same chromosome: 2.188 vs 2.228 (per-scenario correlation
  0.93–0.94) at **~120 ms instead of ~9 s** (75× faster), so thousands of evaluations become affordable.
  Without the cooldown the same masks would score 1.62 in the fast simulator, with it 2.13: the cooldown is
  the main loss, and the threshold attacks it.
- **Results (3 000 fast evaluations each, same start, official fitness after the search):**

  | method | fast cost | official fitness |
  |---|---|---|
  | random search (box ±1) | 2.138 (no improvement) | 2.177 |
  | (1+1)-ES, 1/5 rule | **2.108** | 2.177 |
  | GA (16 ind., tournament 3, uniform crossover) | 2.133 | **2.167** |

  The best fast cost does not give the best official fitness: with this many genes the search starts to
  exploit the approximation errors of the surrogate (over-fitting to the straight-line model).
- **Complexity:** building tracks O(L) view extractions for total path length L (~40 s once, cached);
  one fast evaluation O(k · L · 121 + S · T) (velocity matrix + replay); ES O(E · that), GA the same per
  evaluation plus O(P · n) memory for P individuals.
- **Alternative tried and rejected — segment k-means:** cluster windows of 10–90 pixels (about one cooldown
  of travel) instead of single patches, each window assigned to the form with the lowest mean 1/V. Starting
  from the existing forms it never moved; from k-means++ seeds it reached fast costs 2.16–2.18, worse than the
  2.15 of the refined forms. Removed to keep the code small.

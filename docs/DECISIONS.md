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
  reaches **all 30 samples**: f = **2.685**.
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
- **Later improvement:** the official code is run under `torch.inference_mode()` (no autograd bookkeeping):
  ~15 % faster (10 scenarios: 4.95 s → 4.20 s, one process), identical scores (tested against the plain
  official code in `tests/test_example.py`).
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
  Official fitness: **2.685 → 2.228 → 2.207**.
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
- **Later speed-up (same numbers):** 95 % of an evaluation was `velocity_matrix`, which normalised all
  49 529 terrain patches again on every call although only the forms change. `masks.prepare_patches` now
  computes the terrain part (norms, unit patches) once per track, cached in `Track.velocities`; an
  evaluation of the 30 straight tracks takes **30 ms instead of 81 ms** (2.7×), with identical results
  (tested). After that the replay loop was the larger part (22 of ~33 ms): ~12 000 steps of scalar
  operations on numpy *scalars*, which are several times slower than Python floats. `run_track` now
  converts v to Python lists once per track and runs the same loop on them: **23 ms instead of 32 ms**
  per evaluation, bit-identical (0 differences in 1 300 replays against the old loop, all tests pass).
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

## Decision 5 — Multi-fidelity: coarse search on the surrogate, fine tuning on the official simulator
- **What:** `algorithms.tune_official` takes the GA result from the fast simulator and tunes only 6 numbers
  with the *exact* objective: the morph threshold theta, the steering gain and one scale factor per mask
  (the velocity function compares the norm of a form with the norm of the terrain, so the scale of a mask
  matters independently of its shape). Search: (1+1)-ES, sigma 0.05, all 30 scenarios.
- **Why:** Decision 4 showed that the last part of a long surrogate search over-fits the surrogate. Few
  parameters + the exact objective cannot over-fit, and in 6 dimensions a few hundred evaluations suffice.
- **Result:** 299 official evaluations in 25 min: **2.167 → 2.140** (checked with `udp.fitness`).
  Most of the gain came in the first 100 evaluations (2.153), then it flattens.
- **Complexity:** O(E · S · T · c) time with E ≈ 300, space O(n).
- **Alternatives rejected:** tuning all 485 surrogate genes on the official simulator (each step 9 s;
  a (1+1)-ES in 485 dimensions needs thousands of steps).

## Decision 6 — Is the straight line good enough? A Dijkstra lower bound and an oracle test
- **What:** `src/pathplan.py` builds a grid (every 8 px) in a 100 px corridor around the straight path.
  Moving to one of the 8 neighbours with heading h costs `length / (11 · max_i V(F_i, terrain rotated to h))`
  (best form always available = no cooldown). Our own Dijkstra (binary heap) gives the fastest grid path.
  Then an *oracle* rover — official forms, morphing and cooldown, turn ≤ 45° per step — follows that path
  (look-ahead 30 px) in the official simulator.
- **Why:** to know whether better steering is worth the effort before building it.
- **Result (scenario 1 of every map):** in the free-morphing model the Dijkstra path is 10–24 % faster than
  the straight one. With the real rules the oracle improves the mean from **2.207 to 2.005**; on map 4 from
  2.160 to 1.505. On maps 1 and 3 it is slightly worse (the plan ignores the cooldown). On all 30 scenarios (plans computed
  in parallel in 4 min, Dijkstra 14.9 % faster than straight in the free-morphing model) the oracle scores
  **1.887** against **2.140** for our best straight controller. Conclusion: steering
  around slow terrain is the next big lever.
- **Complexity:** V grid nodes need 8 view extractions each (O(V) official calls, the dominant cost,
  ~20–40 s per scenario); Dijkstra O((V + 8V) log V) time, O(V) space. Tested against brute force over all
  simple paths on 20 random graphs.
- **Alternatives:** A* with the straight-line distance / max speed as heuristic would visit fewer nodes, but
  the view extractions (not the search) dominate the cost, so plain Dijkstra is simpler and fast enough.

## Decision 7 — How good is our morph timing? An exact dynamic programme
- **What:** `fastsim.optimal_schedule_steps` computes, for a track and a set of forms, the fewest steps
  any morph policy could need if it knew the terrain ahead. State (pixel p, form, cooldown c);
  from every state one step moves the rover by round(11·v); at c = 0 it may keep its form or morph to the
  best form for the current terrain (cooldown 8). Positions only increase (v ≥ 1/9 ⇒ p' > p), so the states
  form a DAG and the table is filled from the end of the track backwards.
- **Why:** per-scenario analysis showed that the gap between "straight line, free morphing" (~1.50) and
  the real score (~2.14) is larger than the gain of better steering (~0.23). We need to know how much of it
  better *timing* of morphs could recover.
- **Result (best tuned forms, all 30 tracks, 2 s, `scripts/dp_bound.py`):** threshold policy 2.153 →
  **optimal schedule 1.835** → best form at every pixel without cooldown 1.429 (2 tracks are too long even
  for the optimal schedule). A smarter morph policy could gain up to 15 %; it would need to look at the
  terrain ahead (visible in the network's 89×89 view, ±44 px ≈ one cooldown of travel).
- **Complexity:** O(L · k · 9) time and space per track (L pixels, k = 4 forms): ~50 000 states.
  Verified against brute force over all decision sequences on 10 random tracks.

## Decision 8 — Learning terrain-aware steering by imitating the Dijkstra oracle (DAgger)
- **What:** `src/imitation.py`. Labels: the turn the oracle would make (towards the point 30 px ahead on the
  Dijkstra path). The hand-made wires and the morph output are frozen; conv layers (tanh), the free neurons
  of h1/h2/h3 and the steering output learn a *correction* by mini-batch Adam (written by hand, gradients from
  torch autograd). DAgger: after every training round the network drives, the oracle labels the states it
  visits, the data set grows.
- **Findings:**
  * Fit on the oracle's own states: MSE 0.0294 (label variance) → 0.0155 after 40 epochs (conv weights must
    be initialised large: the terrain view is (h − h_centre)/255 ≈ ±0.1; with small weights the training
    stalls at 0.02).
  * Official fitness, 8 DAgger rounds: 4.12, 2.46, 2.37, **2.188**, 2.27, 2.26, 2.29, 2.24 — never below
    the straight controller (2.140), although the oracle itself scores 1.887.
- **Interpretation:** the oracle follows a *global* plan; from a local 89×89 view the right correction is
  ambiguous, and every wrong correction costs extra distance. The learned policy therefore adds noise more
  than it removes slow terrain. Kept as a documented experiment; not used in the final solution (yet).
- **Complexity:** data collection O(R · S · T · c); one epoch O(|D| · c_train); memory O(|D| · 89²)
  (~2.5 GB after 8 rounds as float32 — the main practical limit).
- **Next ideas:** a *local* oracle whose decision depends only on what the network sees; or let a
  black-box ES tune a few steering features with the official objective.

## Decision 9 — A terrain-aware morph policy with random features, and what it taught us about the objective
- **What:** `src/morphpolicy.py`. The convolutions and the free hidden neurons get *random fixed* weights,
  wired so that the free h3 neurons depend only on the terrain view; their values φ(view) ∈ R^38 are computed
  once per pixel of every track. The morph output becomes `w·φ − c·efficiency + b` (the threshold policy is
  the case w = 0). The 40 numbers are optimised with the (1+1)-ES on the fast simulator (~2 000 evaluations
  in 50 s), then validated officially.
- **Result:** fast cost 2.153 → 2.127–2.136 (3 feature variants), but official fitness 2.174–2.178, worse
  than the 2.140 we started from.
- **Why it failed — the objective is chaotic.** A step-by-step comparison of the official and the fast
  simulator on the same scenario showed both at the same place (28.4 vs 28.3 px along the path) with very
  different speeds (0.586 vs 0.669): the official code rounds the position to whole pixels and the speed
  changes strongly from one pixel to the next. Any small difference shifts all later positions, so the two
  runs drift apart. We improved the surrogate: tracks along the path the official rover really drives
  (`fastsim.build_tracks_from_rollouts`, 0.25 px resolution) instead of the straight segment:
  per-scenario correlation 0.909 → 0.968–0.975, mean fast 2.139 vs official 2.140. But per scenario the
  error stays ≈ 0.06, the same size as the improvements we look for.
- **Consequence for the method:** the surrogate is good for coarse decisions (mask shapes, Decision 4) but
  fine improvements have to be measured with the official simulator. The final stage therefore runs the
  (1+1)-ES directly on the official objective (Decision 10).
- **Complexity:** feature tracks O(L/res) view extractions + one network pass per view (~45 s); one fast
  evaluation O(L · 38 + S · T).

## Decision 10 — Long (1+1)-ES directly on the official objective
- **What:** `scripts/official_es.py`. 44 genes in normalised units: theta, steering gain, 4 mask scales and the
  38 weights of the random-feature morph read-out (Decision 9). q = 0 reproduces the starting chromosome
  exactly (checked by an assertion, after a first run in which a wrong gene count — 46 instead of 44 —
  shifted the threshold genes and made every candidate worse). Every evaluation uses all 30 scenarios.
- **Result:** ~290 evaluations in 45 min: 2.1403 → **2.1393**. The improvements are tiny (4th–5th decimal):
  around this point the landscape is a plateau with chaotic noise, and the read-out weights do not find a
  direction that consistently helps.
- **Complexity:** O(E · S · T · c) time, ~9 s per evaluation on 8 cores; O(n) memory.
- **Restart check:** a second run from the submitted solution with a new seed (11) and half the step size
  (sigma 0.5), 162 official evaluations in 20 minutes, found no improvement (best stays 2.1393).
- **Lesson:** local search around the hand-designed structure has converged. Further progress needs a new
  structure (e.g. look-ahead in the morph decision or steering), not more evaluations.

## Decision 11 — Train on a subset, validate on all 30: why the final tuning uses every scenario
- **What:** `scripts/subset_validation.py` runs the same 6-parameter official tuning as Decision 5, but on a
  training subset of 6 scenarios (scenario 1 of every map), then validates on all 30.
- **Result (407 evaluations, 10 min):**

  | | training subset (6) | other 24 | all 30 |
  |---|---|---|---|
  | start (GA on the fast simulator) | 2.248 | 2.147 | 2.167 |
  | tuned on the subset | **2.213** | 2.162 | 2.172 |

  The subset improves, the unseen scenarios get worse: over-fitting. Because the simulation is chaotic,
  small parameter changes act almost like random re-draws per scenario, and with only 6 scenarios the search
  picks changes that happen to help those 6.
- **Consequence:** subsets are fine for coarse searches (random search baseline, early experiments), but the
  final fine tuning (Decisions 5 and 10) evaluates all 30 scenarios — which is also exactly the official
  objective, so there is no hidden test set to over-fit to.

## Decision 12 — Shape search on high-fidelity rollout tracks (rejected)
- **Question:** the rollout tracks (terrain sampled every 0.25 px along the path the official rover really
  drives) predict the official fitness much better than the straight segments: for the tuned solution the
  surrogate gives 2.1390 against an official 2.1403. Does a shape search on these tracks now transfer?
- **Experiment:** `scripts/rollout_track_search.py`, a (1+1)-ES (sigma 0.3) on the 484 mask genes + theta,
  starting from the tuned solution, with an official check every 250 surrogate evaluations.
- **Result:**

  | surrogate evaluations | surrogate | official |
  |---|---|---|
  | 0   | 2.1390 | 2.1403 |
  | 250 | 2.1139 | 2.1838 |
  | 500 | 2.1115 | 2.1844 |

- **Why:** the tracks are recorded for *one* trajectory. Once the forms change, the speeds change, the rounded
  positions land on different pixels and (chaos, Decision 9) the rover visits terrain that the tracks do not
  contain. Good agreement *at* the solution does not imply good agreement in its neighbourhood, and the
  optimiser goes exactly to the places where the surrogate is wrong (a textbook case of surrogate exploitation).
- **Consequence:** the search was stopped. Shape changes are only accepted when verified on the official
  simulator (Decisions 5 and 10); rebuilding the tracks after every accepted step would be the next option,
  but it costs one official rollout per step and so loses most of the speed advantage.

## Decision 13 — Trust-region model management, and how rough the objective really is
- **What:** `src/trustregion.py` (tested on a toy problem whose model is only right near the current point)
  and `scripts/trust_region_official.py`. Each round rebuilds the rollout tracks around the current chromosome
  (in parallel, `Evaluator.rollout_tracks`, ~130 s), searches the fast simulator only inside a box of relative
  radius r (80 model evaluations), verifies the proposal on all 30 scenarios, accepts only real improvements
  and halves r after a failure (doubles it after a reliable success, rho >= 0.75).
- **Why:** the standard remedy for Decision 12 (surrogate exploited far from where it is valid).
- **Result (start: tuned solution, official 2.1403):**

  | round | radius r | model | official | |
  |---|---|---|---|---|
  | 0 | 0.050 | 2.1390 → 2.1201 | 2.1403 → 2.1657 | reject |
  | 1 | 0.025 | 2.1390 → 2.1147 | 2.1403 → 2.1591 | reject |
  | 2 | 0.0125 | 2.1390 → 2.1173 | 2.1403 → 2.1604 | reject |
  | 3 | 0.0063 | 2.1390 → 2.1186 | 2.1403 → 2.1538 | reject |
  | 4 | 0.0031 | 2.1390 → 2.1370 | 2.1403 → 2.1504 | reject |

  The radius fell below its minimum after 5 rounds: no step was accepted at any radius.
- **Roughness measurement (`scripts/roughness.py`, figure `docs/img/roughness.png`):** along 3 random
  directions, perturbations of relative size eps = 1e-4 … 3e-2:
  * the official fitness gets **worse in all 18 cases**; already at eps = 1e-4 (0.01 % change of every gene)
    it moves by 0.002–0.003, about 100× more than a smooth function would (slope ≈ 0.4 instead of 1 on log-log);
  * the model changes are of similar size but their sign is unrelated to the official change.
- **Interpretation:** the objective is piecewise constant with tiny pieces (pixel rounding of the position,
  argmax over forms, the morph threshold, the 6 px arrival test): any change moves some rover across a
  pixel boundary and the trajectories diverge. The tuned solution is the best of ~300 official evaluations,
  so it sits in an unusually good "piece" — every neighbour is worse on average (selection effect).
  **Control experiment** (`roughness.py results/ga_start.npy 3 untuned`, the *untuned* GA start, official
  2.1673): only 12 of 18 perturbations are worse (6 improve), and at eps = 1e-4 the changes are 0.0003–0.0008
  instead of 0.002–0.003. Around an ordinary point the landscape is rough but unbiased; the tuned point is a
  lucky, sharp minimum — as expected from selecting the best of many noisy-looking evaluations.
  No local model can predict which piece a neighbour lands in, so model-based local search cannot work here;
  only direct search on the official objective (Decisions 5, 10) improves it, and with diminishing returns.
- **Complexity:** per round O(S · (T · c + L / res) + 80 · cost(m) + S · T · c); memory O(Σ L / res · 121).
- **Alternatives:** smoothing the objective by averaging over small perturbations (costs many official
  evaluations per point); a larger structural change (look-ahead steering / morphing) instead of fine tuning.

## Decision 14 — How much would looking ahead help the morph decision, and can the network do it?
- **What:** `fastsim.run_track_lookahead` (tested: window 0 equals `run_track`; on a track with a short
  "bump" it skips the useless double morph) and `scripts/lookahead_study.py` (figure `docs/img/lookahead.png`).
  The official rules fix *which* form a morph gives (the best for the terrain under the rover); the network
  only decides *when*. The look-ahead rule asks to morph only if that form is also faster than the current
  form on average over the next W pixels of the path.
- **Result (best tuned forms, straight tracks, theta re-optimised per W):**

  | window W (px) | 0 | 8 | 16 | 24 | 32 | 44 | 64 | 96 | DP |
  |---|---|---|---|---|---|---|---|---|---|
  | fast score | 2.153 | 2.057 | 2.000 | 1.951 | **1.934** | 1.949 | 1.954 | 2.041 | 1.835 |

  A look-ahead of ~32 px — inside the network's 89×89 view (±44 px) — would recover about 70 % of the gap
  to the perfect schedule (−10 %). Longer windows get worse: they average over terrain the rover will only
  reach after the next cooldown.
- **Can a linear read-out of terrain features do it?** The rule needs the speed of the *current* form ahead,
  i.e. the official, non-linear velocity function of every form evaluated on the terrain ahead, from a view
  that is not rotated with the heading. A linear read-out of view features only knows "how good is the best
  form ahead" and e_prev. We tested that whole family with the *true* speeds (an upper bound for any learned
  version): morph iff ahead_best − λ·e_prev > b, over a grid of λ and b → best 2.129 (W = 0) and 2.151–2.159
  for W = 16–44. **No gain** — the information that matters (current form vs best form ahead) is exactly
  what such a rule cannot see. This also explains why the random-feature policy of Decision 9 could not win.
- **A rule that does know the current form** (the network gets it as a one-hot input): "morph iff the
  current form is slow on average within ±16 px of the rover". The window is symmetric, so it needs no
  heading, and with the true speeds it reaches **2.025**. Could the view predict those means linearly?
  (`scripts/lookahead_information.py`, train on even / test on odd tracks):

  | features (linear read-out) | test R² form 0 / 1 / 2 / 3 | rule score |
  |---|---|---|
  | true ±16 px means (upper bound) | 1 / 1 / 1 / 1 | 2.025 |
  | velocity of every form on 9 *unrotated* patches around the rover (oracle) | 0.88 / −0.10 / −0.27 / −0.07 | 2.105 |
  | 38 random tanh terrain features (Decision 9) | 0.03 / −0.19 / −0.33 / −0.17 | 2.165 |

  Even the oracle features fail for forms 1–3: these masks are not rotation-symmetric, so their speed depends
  on the *heading*, while the network's 89×89 view is not rotated with the rover. The obstacle is this
  missing rotation, not the size of the network.
- **Consequence:** the biggest remaining improvement (−10 %) needs a network that computes per-form speeds
  over the terrain ahead (rotation by the heading + the velocity function inside the convolution layers).
  This is far beyond hand-designed wires and needs a gradient-free search in thousands of dimensions with a
  9 s objective; we document it as future work instead of pursuing it.
- **Complexity:** one look-ahead replay O(k·L) set-up (prefix sums) + O(T) steps; the study takes ~8 s.

## Decision 15 — Comparing stochastic optimisers over seeds with an exact rank test
- **What:** `scripts/compare_seeds.py` runs random search, (1+1)-ES and the GA 10 times each (seeds 0–9,
  2 000 fast-simulator evaluations, same start, in parallel) and compares the final costs with the exact
  two-sided Mann-Whitney U test in `src/stats.py` (tested on hand-computed cases).
- **Why:** one run per method (README 4.2, first table) cannot tell a real difference from luck. The rank test
  needs no normality assumption, which matters for 5 values of a skewed quantity.
- **How the test works:** U counts the pairs (a_i, b_j) with a_i < b_j. Under "no difference" every split of
  the pooled values into two groups is equally likely; p = share of splits whose U is at least as extreme as
  the observed one. Brute force enumerates all C(n+m, n) splits (252 for 5 + 5, 184 756 for 10 + 10).
  Without ties a dynamic programme gives the whole U distribution: take the largest pooled value — if it is
  in the second sample it adds n pairs, otherwise none — so f(n,m)[u] = f(n−1,m)[u] + f(n,m−1)[u−n];
  O(n²m²) time and space. Tested against the brute force on random samples. Measured
  (`scripts/stats_scaling.py`, n = m): DP log-log slope 4.13–4.26 (theory 4); enumeration ×4.4–4.8 per
  extra run (theory: C(2n, n) grows towards ×4, times the n² of computing U) — n = 9 takes 19 s by
  enumeration and under 1 ms by DP.
- **Result (10 runs):** ES 2.1139 ± 0.0037, GA 2.1320 ± 0.0052, random search 2.1382 ± 0 (never improves);
  p = 1.1·10⁻⁵ for every pair, the minimum possible with 10 + 10 runs (complete separation). With 5 runs
  the first experiment had already given p = 0.008, the minimum for 5 + 5.
- **Step-size restarts** (`one_plus_one_es(..., restart_below=0.05)`): the convergence plot shows the ES
  stalling after ~500 evaluations because the 1/5 rule shrinks sigma. Resetting sigma to its initial value
  when it falls below 5 % of it escapes local minima on Rastrigin (test), but on our problem it is slightly
  *worse*: 2.1196 ± 0.0049 vs 2.1139 ± 0.0037 (10 runs, p = 0.029; with 5 runs the same trend was not yet
  significant, p = 0.056); still better than the GA (p = 0.0003). The stall is not a clean local minimum but a rough plateau, and the big steps after a reset
  land far from the good region. Kept as an option, not used.
- **Alternatives:** Welch's t-test (assumes normal means — doubtful with 5 runs); more runs (each costs
  ~4 minutes of CPU per method).

## Decision 16 — Rotation-symmetric forms: removing the heading problem costs too much
- **Idea:** Decision 14 failed because the speed of our asymmetric forms depends on the heading, which the
  unrotated 89×89 view cannot show. A *radial* mask (value depends only on the distance from the centre) is
  equally fast in every direction, so its speed around the rover could in principle be read from the view.
- **What:** `scripts/radial_forms.py`. A radial 11×11 mask has 20 different rings, so the search space is
  4 × 20 + θ = 81 genes; (1+1)-ES on the fast simulator (2 000 evaluations, 2 seeds).
- **Result (fast simulator, straight tracks):**

  | forms | threshold policy | DP bound | look-ahead ±8/16/32 px |
  |---|---|---|---|
  | tuned asymmetric (reference) | 2.153 | 1.835 | 1.93–2.02 (Decision 14) |
  | the same, radially averaged | 2.449 | | |
  | radial, optimised | 2.293 | 2.242 | 2.293 / 2.293 / 2.293 |

  The optimiser drives θ to 0 (never morph): one radial form is best on 78 % of the pixels, so the forms are
  too similar for morph timing to matter, and look-ahead gains nothing.
- **Interpretation:** the forms are good *because* they are directional — they match the orientation of the
  terrain under a rover that drives towards its sample. Symmetry costs 0.14 and leaves nothing to gain.
  The look-ahead gain of Decision 14 is real only for asymmetric forms, and then it needs heading-aware
  convolutions.
- **Complexity:** expanding 80 ring values to 4 masks O(4·121); the rest as Decision 4.

## Decision 17 — Ablation: which components of the final solution actually matter?
- **Why:** the progress table (README 4.1) shows the components in the order they were *added*, so each one
  is judged only next to the earlier ones. An ablation answers the opposite question: starting from the final
  chromosome, how much does the fitness drop when *one* component is switched off and everything else stays?
- **What:** `scripts/ablation.py`, one official evaluation (all 30 scenarios) per variant, ~2 minutes in all.

  | variant (everything else as submitted) | official fitness | change |
  |---|---|---|
  | full solution | 2.1393 | — |
  | random-feature morph read-out off (38 weights → 0) | 2.1393 | **0** (identical to all digits) |
  | threshold θ = 0.35 from the GA instead of the tuned 0.343 | 2.1483 | +0.009 |
  | forms before the fast-simulator and official search (k-means + surrogate ES) | 2.1707 | +0.032 |
  | steering gain × 0.5 | 2.1831 | +0.044 |
  | steering gain × 2 | 2.2103 | +0.071 |
  | morph whenever the cooldown allows (no threshold) | 2.2171 | +0.078 |
  | never morph (always form 0) | 2.5226 | +0.383 |
  | all four forms = all-ones masks | 2.6843 | +0.545 |

- **Result:** the forms are the most important part (+0.55 without them; even the forms from before the fast-simulator and
  official search keep 94 % of the gain), then morphing at all (+0.38), then *when* to morph (+0.08 for the greedy rule),
  then the steering gain. The random-feature read-out of Decision 9, although its 38 weights were part of the
  final 44-parameter ES (Decision 10), has **no effect**: its weights stayed tiny (|w|₁ = 0.01), so out[0]
  never changes sign because of it. The last improvement 2.1403 → 2.1393 therefore came from θ, the gain and
  the mask scales. We keep the read-out in the chromosome (removing it changes nothing) but state it here, so
  that no one credits the submitted score to it.
- **Per scenario** (`docs/img/ablation_scenarios.png`, every variant on every scenario): the mean hides
  that every component helps some scenarios and hurts others. Morphing matters most on maps 3, 4 and 5
  (never morphing costs +0.72, +0.70, +0.48 per scenario there, but only +0.02 on map 6 and +0.10 on map 1);
  the worst single case is map 5 / scenario 4 (+1.57). Yet never morphing is *better* in 6 of 30 scenarios,
  up to −0.34 on map 4 / scenario 4, and the greedy rule (morph whenever allowed) collects the sample of map
  5 / scenario 5 that we miss (2.544 → 2.196) while losing on 22 other scenarios. One chromosome has to serve
  all 30 scenarios, and the threshold rule is the best *compromise*, not the best rule for every scenario; the
  DP bound of Decision 7 (1.835) is what a per-scenario-optimal timing would give.
- **Sensitivity:** changing θ by only 0.007 costs 0.009, and halving or doubling the gain costs 0.04–0.07:
  the tuned values sit in a narrow valley, in line with the roughness measured in Decision 13.
- **Sensitivity lines** (`scripts/sensitivity.py`, 2 × 21 official evaluations, `docs/img/sensitivity.png`):
  the official fitness along θ (tuned ± 0.05) and along the gain (tuned × 0.8 … 1.2), all else as submitted.
  - *θ* has a real valley: 2.145–2.150 for θ ∈ [0.333, 0.353], rising to 2.16 at both ends; the submitted
    θ = 0.343 is its lowest point (2.1393), the neighbours 0.005 away give 2.145 and 2.147.
  - *gain* has **no** valley: the curve jumps between 2.159 and 2.195 (median step 0.0105), and the submitted
    gain is an isolated pit: one grid step (±0.08, 2 %) on either side already gives 2.172–2.173.
  - **Meaning:** the score 2.139 is exact (the 30 scenarios are fixed and the simulation is deterministic),
    but it sits in a very narrow pit that the ES found among hundreds of noisy evaluations. A
    "typical" point of the same structure scores about 2.15–2.18. This is the roughness of Decision 13
    seen directly (how much of it is luck is measured below), and the reason why we do not claim the
    solution would keep 2.139 on other scenarios (README, section 6). It also explains why no local model could improve it: one step in any direction
    leaves the pit.
  - *How wide is the pit?* `sensitivity.py --fine`: the gain ± 0.08 in steps of 0.01 (17 official
    evaluations). Only the submitted point and its neighbour 0.01 below (2.1436) are within 0.005 of the
    best; 0.01 above gives 2.148, 0.02 below 2.151, and 0.03–0.04 away 2.158–2.168. The pit is about 0.03
    wide (< 1 % of the gain), and no point of the fine grid beats the submission, so there is no deeper
    pit hidden next to it.
  - *Combinations* (`scripts/pit_grid.py`, θ ± 0.0075 × gain ± 0.03, 7 × 7 = 49 official evaluations,
    `docs/img/pit_grid.png`): the low values form a narrow trench along θ at gain 3.96–3.97 (2.139–2.148),
    while 0.02–0.03 to either side in gain every θ gives 2.149–2.168 (grid median 2.155). The best grid point
    is the submission itself; only 3 of 49 points are within 0.005 of it. So the ES did find the bottom of
    this trench, and a joint search of the two parameters it tuned finds nothing deeper.
  - *The other four tuned parameters* (`sensitivity.py --scales`: each mask scale × 0.95 … 1.05, 11 points,
    44 official evaluations, `docs/img/sensitivity_scales.png`): the same picture in every direction. A 1 %
    change of any one mask scale costs 0.013–0.034 (form 0: 2.1525 / 2.1615; form 1: 2.1737 / 2.1689;
    form 2: 2.1728 / 2.1722; form 3: 2.1636 / 2.1681), and none of the 40 other points beats the submission.
    Only the scale of form 0 shows a trend (smaller is clearly worse: 2.18–2.19 below 0.98); the other three
    lines are flat noise between 2.15 and 2.18. So the submitted point is a pit in all six tuned directions,
    and a randomly chosen nearby point scores clearly worse (2.177 on average, measured next).
  - *How lucky is 2.139?* (`scripts/selection_effect.py`, `docs/img/selection_effect.png`.) 300 random points
    around the submission, all six tuned parameters perturbed at once (θ ± 0.01, gain ± 0.04, every scale ×
    0.98…1.02), score 2.177 ± 0.0085 (best 2.153, none ≤ 2.139; a first run with 60 points gave
    2.178 ± 0.008). If a search only drew independent tickets from this distribution, the expected best of n
    draws would be μ + σ · E[min of n standard normals] (order statistics, estimated by Monte Carlo):
    2.155 for n = 100 and 2.150 for n = 750, the number of official evaluations of Decisions 5 and 10
    together. The model is checked on the sample itself: its best of 300 is 2.1529, the prediction for
    n = 300 is 2.1521, so the lower tail is *not* heavier than normal. The submission is 0.010 below the
    best-of-750 prediction and 4.4 σ below the mean. So the *selection effect alone does not explain it*:
    the official ES followed structure that random draws do not see (the θ valley, correlations between
    the parameters). The θ × gain grid shows that structure: its
    14 points in the trench (gain 3.96–3.97, every θ) average 2.146, better than even the best of 750
    random draws (2.150), while the other 35 average 2.158. The ES found the trench, and the submission is
    its deepest point.
    This corrects the simpler reading of the sensitivity lines above: the pit is narrow, but finding it was
    the search's work, not only luck among many tickets.
- **Complexity:** every row of the ablation, every point of a line or grid and every random sample is
  one official evaluation, O(S · T · c); in all 9 + 42 + 17 + 49 + 44 + 300 ≈ 460 evaluations, ~40 min
  on 8 cores. The order-statistics estimate is a Monte Carlo of R = 20 000 repeats, O(R · n).

## Decision 18 — Code review: one copy of every algorithm, each refactor proven identical
- **Why:** code that exists in several copies can drift apart, and the student has to explain every copy.
  A review of `src/` and `scripts/` (searching for repeated code, unused functions and unused imports with
  small AST scripts) found four duplications; none of the 13 modules has dead functions or unused imports.
- **What changed, and how each change was verified:**

  | duplication | now | verification |
  |---|---|---|
  | official mask bounds (clip to ±100, centre > 0) written by hand in 5 places | `layout.clip_masks`, constants `MASK_BOUND`, `CENTRE_MIN` | test against the old two-line formula |
  | the (1+1)-ES 1/5-rule loop copied inside `masks.refine_es` | `refine_es` calls `optimizers.one_plus_one_es` | reference test: the old loop and the new call give bit-identical forms and history |
  | the replay loop in `run_track`, `run_track_lookahead` and `lookahead_information.run_rule` | one loop, `run_track(..., gate=G)`; the other two only build the gate | 1 300 replays old vs new: 0 differences; an independent replay in the tests |
  | `pickle.load(open(...))` in 11 scripts (file never closed) | `fastsim.load_tracks` | round-trip test; `dp_bound.py` reproduces 2.153 / 1.835 / 1.429 |
  | two-stage screening reached into the private `Evaluator._map` with `_job` (2 scripts, + the path recorder) | `Evaluator.candidate_scores(candidates, scenario)`, public `Evaluator.map` (added on 2026-12-06) | test: equal to `scenario_score` for every candidate, simulations counted |

  Also: two scripts read θ by hand as `b_out[0] / 10` (now `controller.read_theta`), one script wrote a
  pickle without closing the file, and `random_search` rounded the integer genes by hand (now
  `layout.clip_to_bounds`, identical samples). `python tasks.py run` was re-run end to end afterwards.
- **Speed (same review):** the replay loop now runs on Python lists instead of numpy scalars: one fast
  evaluation 32 → 23 ms, bit-identical (Decision 4). *Rejected:* computing the velocities of all 30 tracks
  in one call instead of 30: slower (16–18 ms vs 12–13 ms, the 4 × 49 529 temporaries no longer fit the CPU
  cache) and not bit-identical (differences of 5·10⁻¹⁶).
- **Rule we followed:** a refactor is only kept if it is shown to give exactly the same numbers; otherwise
  every result in this log would have to be re-measured.

## Decision 19 — Terminal guidance: aim beside the sample when close to it
- **Why:** the new pictures of the official runs (`scripts/rover_paths.py`, `scripts/rover_animation.py 5 5`)
  showed *how* the map 5/5 sample was missed: the run ended at step 424, not 500, because the rover left the
  allowed area. At step 423 it was 6.77 px from the sample (radius 6), the next step of 4.6 px put it 2.15 px
  from the sample but at x = 2748.67 > 2748. On that straight line the points inside both the radius and the
  border form a window only ~2.3 px long, shorter than one step; along the border the window would be ~10.8 px.
  The random perturbations of the "missed samples" finding below (0 of 980 useful) could not change the
  direction of approach; a rule can.
- **What:** `controller.add_terminal_offset(x, r, offset)` (README 3.14). A free layer-1 neuron computes
  near = hardtanh(100 (r − d/d0)) from the relative distance input and adds c · (near + 1)/2, c = offset/180°,
  onto the angle wire of layer 2. Close to the sample the proportional controller then holds the heading
  `offset` degrees beside the sample, so the rover arrives on a curve. Far from it the network is unchanged
  (test: identical outputs for d/d0 above the ramp, and exactly gain · c added below it). 100 is the largest
  weight the official bounds allow, so the switch is a ramp over 2 % of d0.
- **Search (`scripts/terminal_guidance.py`):** coarse grid r ∈ {0.01 … 0.06} × offset ∈ {−40° … +30°}
  (72 points), stage 1 on map 5/5 only (35 s), stage 2 the 34 hits on all 30 scenarios; then a fine grid
  r ∈ {0.004 … 0.015} × offset ∈ {−14° … −2°} (42 points, all on 30 scenarios, 203 s).
- **Result:**
  - *Systematic, not luck:* every offset from −8° to −25° collects the sample at every radius tried (−4° and −6°
    at most radii, −30° and −40° only at the smallest), every positive offset misses it. The sign matters because the border is on the right
    of the approach: aiming beside the sample on the inside keeps the last steps inside the area.
  - Collecting the sample alone gives 2.1393 → 2.1261 (map 5/5: 2.544 → 2.150).
  - Larger radii or offsets change the last steps of the other routes as well: from r = 0.015 or 20° on,
    up to 22 of 30 scenarios get worse (offsets of −25° to −40° cost up to +0.3).
  - The best grid point, **r = 0.008, offset = −14°**, gives **2.125329** (`udp.fitness`, re-read from the
    submission file): map 5/5 is collected and on maps 1/4, 3/2 and 6/1 the rover enters the sample radius one
    step earlier; no scenario is worse. Without the rule the same chromosome scores exactly 2.1392629.
  - Honest split: 0.0131 of the gain is the map 5/5 sample and is robust (it appears in 34 + 31 grid points);
    the last 0.0008 comes from one-step changes on three other maps and is chosen out of 42 points, so it is
    of the same "selected on these 30 scenarios" kind as the 4th decimal of Decision 10.
- **Complexity:** building the rule O(n) (copy of the chromosome), no extra cost per time step. Search:
  O((G + 30 H) · T · c) for G grid points and H hits; here 72 + 34·30 + 42·30 ≈ 2 350 scenario runs, ~4 min
  on 8 cores.
- **Alternatives:** random perturbations of the masks (screening below: they hardly move the end of the path);
  a per-scenario target shift (not possible: the network only sees the angle and the relative distance, not
  the map or the scenario); a hard switch at an absolute distance in pixels (no such input; d/d0 is the only
  distance the network gets).
- **Note on the earlier analyses:** the ablation, the sensitivity lines and the selection-effect study of
  Decision 17 were done on the 2.139 solution. The rule only changes the last 1.8 % of every route (d/d0 < r + 0.01), so
  their conclusions about the forms, θ and the gain are unchanged.

## Decision 20 — Held-out scenarios: which improvements generalise?
- **Why:** every step of the solution was chosen on the 30 official scenarios, so the official fitness mixes
  real skill with fitting to those 30 (README section 6, point 3). The pit-shaped optimum (Decision 17) and the
  terminal guidance (Decision 19) made the question pressing.
- **What:** `src/heldout.py` draws new scenarios on the six official maps: landing site uniform in the allowed
  area (10 px margin), sample at a uniform distance of 250–3 500 px in a uniform direction, redrawn until it is
  inside the allowed area (rejection sampling). The official simulator reads the positions from its module
  table `SCENARIO_POSITIONS`, so `heldout.run` writes the new pair into one slot, calls the unchanged
  `run_single_scenario` and restores the slot (tests: an official pair gives exactly the official score; the
  table is unchanged afterwards). Pitfall found on the way: `esa_problem.load_udp` loads the official file as
  a *second* module instance, so the table must be taken from the globals of `run_single_scenario` itself;
  writing into `importlib.import_module("official.morphing-rovers")` silently changed nothing.
- **Experiment (`scripts/heldout_study.py`, seed 2026, 60 scenarios):** the seven stages of README 4.1 on the 30
  official and the 60 new scenarios; changes compared per scenario (paired), mean ± standard error.
- **Result:** the GA step (θ + forms on the fast simulator) carries over completely (−0.040 officially,
  −0.046 ± 0.017 new, 39 of 60 better); the official 6-parameter tuning about half (−0.027 vs −0.014 ± 0.007);
  the k-means forms a third (−0.457 vs −0.155 ± 0.065, with 31 of 60 new scenarios worse: the official
  scenarios happen to punish the all-ones form); the long official ES (−0.0011 vs −0.0001 ± 0.0005) and the
  terminal guidance (−0.0139 vs exactly 0, no new scenario changed at all) do not carry over.
- **Sign test:** counting scenarios instead of averaging (exact two-sided sign test, `stats.sign_test_p`,
  O(n) with exact integers, checked against enumerating all 2^n sign patterns): only the GA step makes
  significantly more new scenarios better than worse (39 / 19, p = 0.012; with official lengths 37 / 21,
  p = 0.048). The k-means forms (28 / 31, p = 0.79) and the official tuning (18 / 13, p = 0.47) gain on
  average through large gains on a minority of scenarios.
- **Interpretation:** the more parameters were tuned directly on the 30 scenarios, and the finer the
  improvement, the less of it is skill. This is consistent with the roughness (Decision 13) and the narrow pit
  (Decision 17): fourth-decimal gains are properties of the 30 scenarios, not of the rover. For the
  competition they still count (it scores exactly these 30); in the report we claim them only as such.
- **Complexity:** drawing n scenarios: expected O(n / p) draws, p = acceptance rate of the goal (about one
  half here). Scoring: one official run per stage and scenario, O(K · (30 + n) · T · c) for K stages;
  7 · 90 = 630 runs, 3 min on 8 cores.
- **Check of our own sampling (same day):** the uniform distance with rejection prefers short routes (a long
  route fits on the map less often): mean T_min 91 steps against 150 officially. `random_scenarios(...,
  lengths="official")` keeps a distance drawn from the official ones (± 10 %) fixed and redraws only the start
  and the direction (mean T_min 155). Same seven steps on that set: GA −0.033 ± 0.012, official tuning
  −0.010 ± 0.005, k-means −0.130 ± 0.049, first official ES −0.0015 ± 0.0017, terminal guidance
  −0.0002 ± 0.0002, second official ES +0.0002 ± 0.0012: the conclusions do not depend on the route lengths.
  The levels still differ (1.90 vs 2.12): with equal lengths, the reached official runs are slower on five
  of the six maps (T/T_min 2.11 vs 1.88; map 4: 2.16 vs 1.68, map 3: 2.38 vs 2.02; map 2 similar), i.e. the
  official routes cross slow terrain more often.
- **Alternatives / limits:** new *maps* would be the stronger test but only the six official height maps
  exist; 60 scenarios give standard errors of 0.0005–0.06 for the changes, enough to separate "carries over"
  from "does not" for every step; the absolute levels are not comparable (random scenarios are easier: 59 of
  60 reached, mean 1.86).

## Decision 21 — Should the morph threshold depend on how far the sample still is?
- **Why:** a form change costs the 8-step cooldown. Near the end of the route there is little road left on
  which a new form can pay that back, so one could expect *fewer* changes to be better there; the opposite
  argument also holds: the cooldown only hurts when it blocks a better change later, and near the end few
  later changes remain, so *more* changes could be better. Held-out scenarios (Decision 20) let us test such a
  general rule on scenarios it was not chosen on.
- **What:** `controller.add_endgame_threshold(x, r, delta)`: a second free layer-1 neuron computes the same
  "near" signal from d/d0 and adds delta·(near + 1)/2 onto the efficiency wire, so for d/d0 < r the rover morphs
  only if v_prev < θ − delta (test: the morph command changes by exactly −10·delta close to the sample, the
  steering not at all). `scripts/endgame_morph.py`: 36 (r, delta) points, each on the 30 official and the 60
  held-out scenarios, paired against the submission (3 400 simulations, 13 min).
- **Result:** both hypotheses are wrong.
  - Fewer changes near the end (delta > 0) is worse on both sets, the more the larger r and delta (up to
    +0.18 official, +0.11 held-out for r = 0.2, delta = 0.4).
  - More changes near the end (delta < 0) is also worse as soon as r ≥ 0.3 or |delta| ≥ 0.2 (up to +0.045
    official, +0.030 held-out).
  - The only point better on both sets, r = 0.1 and delta = −0.1, is within one standard error on both
    (official −0.0008 ± 0.0009, held-out −0.0014 ± 0.0013).
- **Conclusion:** one constant threshold θ along the whole route is already close to the best rule of this
  form; the value of a form change does not depend measurably on how much of the route is left. The
  remaining gap to the DP bound (1.835) comes from *which* terrain lies ahead, not from *how much*
  (Decision 14).
- **Complexity:** building the rule O(n); the study O(G · (30 + n) · T · c) for G grid points and n held-out
  scenarios.
- **Decision:** rejected; the submission does not use the rule (a gain inside one standard error is not
  worth a second rule that the student has to defend). The code and the test stay as a documented
  negative result, like DAgger (Decision 8).

## Decision 22 — A second official ES on top of the terminal guidance
- **Why:** the terminal guidance (Decision 19) changed the end of every route a little, so the 44 parameters of
  the official ES (Decision 10: θ, gain, 4 mask scales, 38 read-out weights) were no longer tuned for the new
  chromosome. The rule's own 4 genes are not part of the ES vector (checked: `build(0)` reproduces the
  submission gene for gene), so the ES cannot undo it.
- **What:** `scripts/official_es.py` from the Decision 19 chromosome, 60 min, seed 11, σ = 0.5 (a restart:
  new seed, smaller step), all 30 scenarios per evaluation.
- **Result:** 606 evaluations, 2.125329 → **2.123711** (`udp.fitness`, re-read from the submission file);
  nothing in the first 30 min, then eight small steps. Per scenario: five better (2/1, 2/4, 3/3, 5/3, 5/5),
  one slightly worse (6/1), 27/30 samples as before.
- **Generalisation (Decision 20):** −0.0016 officially, −0.0000 ± 0.0005 on the 60 held-out scenarios (3
  better, 2 worse): like the first official ES, this step is fitted to the 30 scenarios. It counts for the
  competition, which scores exactly these 30, and we report it as such.
- **Complexity:** O(E · 30 · T · c) for E evaluations; 606 · 30 = 18 180 scenario runs in 60 min on 8 cores
  (partly shared with the held-out and end-game studies running at the same time).
- **Third run, no gain:** the same ES from 2.123711, 120 min, seed 13, σ = 0.3 (a smaller step, since the
  last successful steps of the second run were small): 1 448 evaluations, **no improvement** (best still
  2.1237): around this point the 44-parameter ES finds no better step at the step sizes we can afford.
  The submission stays at 2.123711. (The CPU was partly shared with the figure scripts of the same afternoon.)

## Finding — why samples are missed
Checked with the best solution (official fitness 2.139):
- **Map 2/scenario 1, map 3/scenario 3, map 6/scenario 5:** very long routes (T_min = 316, 317 and 213 steps);
  with a mean speed factor of ~0.6 the 500 steps are not enough. The rover ends 1 412, 500 and 419 px away.
  Only faster forms / better morph timing / better steering (Decisions 6–7) can fix these.
- **Map 5/scenario 5 is special:** the sample lies at x = 2749.6, but the official code ends a scenario as
  "left the map" as soon as x > 2748 (MIN_BORDER_DISTANCE = 52 px), and it checks this *before* checking
  the sample. The sample is therefore 1.6 px outside the allowed area and can only be collected by stopping
  inside a ~4.4 px-wide strip (2743.6 ≤ x ≤ 2748 within 6 px of the sample). Our rover reached 2.2 px from the
  sample — but on the wrong side of the border, so it scores as a failure (d/d0 = 0.001). With steps of up to
  11 px this is largely a matter of luck; approaching along the border instead of across it would help.
- **Can we buy that luck? (`scripts/screen_scenario.py`, two-stage screening):** perturb the masks of the
  submitted solution, score each candidate only on map 5/scenario 5 (cheap, in parallel), and score the few
  that collect the sample on all 30. Results: eps = 1e-3: 0 of 140; eps = 3e-3: 0 of 840; eps = 1e-2: 1 of 280
  (that scenario 2.544 → 2.150, but all 30 got worse because the other scenarios lose more than the 0.013
  gained). Small perturbations hardly move the end of the path, large ones damage the other 29 scenarios;
  the submission is unchanged. Collecting this sample needs a different approach direction, not noise.
  **Solved by Decision 19:** a different approach direction (terminal guidance) collects it.

## Finding — how often is the rover in its fastest form?
Checked with the submission (official fitness 2.123711), on the official runs themselves:
- **How:** `trajectories.record` wraps the rover's own `velocity_calculation` so that every step also
  evaluates the official `velocity_function` of all four forms on the same terrain patch (the official loop
  is unchanged; a test checks that the active form's value equals what `Record` stores, exactly).
- **Result:** of the 8 958 steps of the 30 runs, 44.6 % are driven in the fastest form (per run 27 %–87 %).
  Mean speed factor 0.482; always in the fastest form it would be 0.698 (+45 %).
- **Meaning:** a morph always gives the fastest form for the terrain below, so with fixed forms the whole
  gap comes from the morph *timing*. It is an upper bound only: the 8-step cooldown makes part of it
  unavoidable, and the reachable optimum is the DP schedule of Decision 14 (fast score 1.835 vs 2.153).
  This is the same conclusion as Decisions 9 and 14 (the morph decision is the hard, open part), now seen
  on the official runs instead of the fast simulator. Shown step by step in the replay page (form bars).
- **Why slower forms? (`scripts/form_speeds.py`)** The cooldown is not recorded but follows from the forms
  (`RoverPath.locked_steps`: the 8 steps after a form change; checked: two recorded changes are never closer
  than 9 steps). Of the lost speed factor (0.216 per step): **73 %** falls on locked steps (39.8 % of all
  steps), 17 % on the step of a morph itself (the official code computes the speed before the morph), and
  only **10 %** on steps where a morph was allowed and the network did not ask for one (7.2 % of the steps).
  So the network's "when" decision is rarely a missed chance in the moment; the loss is the price of having
  morphed earlier — which is exactly the trade-off the look-ahead of Decision 14 is about (spend a morph
  only if the new form stays the better one long enough).
- **Did each morph pay off? (`form_speeds.morph_gains`)** For each of the 753 form changes: (speed of the
  new form − speed of the old form) summed over the steps until the next change, on the positions of the
  real run (an approximation: without the morph the rover would drift slightly elsewhere). 64.4 % paid off,
  35.5 % did not; the bad ones cost 517 speed-factor steps = 0.058 per step (≈ 12 % of the mean 0.482).
  Avoiding them is what the look-ahead of Decision 14 would do (−10 % in the fast simulator): two different
  measurements (speed here, score there) give a remaining gain of a similar size.

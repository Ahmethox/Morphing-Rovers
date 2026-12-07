# Morphing Rovers

Algorithm Design & Analysis project, based on the ESA SpOC 2 challenge
[Morphing Rovers](https://optimise.esa.int/challenge/spoc-2-morphing-rovers/About).
Problem statement: [docs/PROBLEM.md](docs/PROBLEM.md).

<!-- vsi:status:start -->
**Progress / Progresi:** `████████████████ 100%  (21/21)`  
**All requirements done / Të gjitha kërkesat u kryen.**
<!-- vsi:status:end -->

## Summary
* **Result:** official fitness **2.123711** (the example chromosome scores 7.985, random search 9.36; 1.0 would
  be perfect). 27 of the 30 samples are collected. Submission: `submission/morphing-rovers.json`.
* **How:** a steering controller written by hand into the network weights, rover forms designed by a
  clustering of the terrain (velocity k-means), a 75×-faster 1-D simulator for the search, and a
  multi-fidelity (1+1)-ES that makes the final decisions on the exact official simulator; close to the sample a
  terminal-guidance rule aims slightly beside it (this collects a sample that lies just outside the allowed area).
* **Analysis:** exact lower bounds (Dijkstra for steering, dynamic programming for the morph timing), a
  measured explanation of why surrogate models stop helping (the objective is rough at the 0.01 % scale),
  a statistical comparison of the optimisers over seeds, an ablation and sensitivity study of the tuned
  solution (what each component is worth, how narrow the optimum is, how much of it is luck), a held-out
  test on 60 new scenarios of the same maps that separates real skill from fitting to the 30 official ones
  (4.6), and theory-vs-measurement checks of every complexity claim.
* **Pictures of the real runs:** every official run is recorded step by step (`src/trajectories.py`); a
  figure of all 30 paths, the six maps with their scenarios, animations, the same scenarios after different
  steps of the project, and an offline replay page (`docs/viewer/rover_viewer.html`) that also shows 12
  held-out scenarios and, on request, the starting solution beside the submitted one. The pictures showed why
  the map 5/5 sample was missed, which led to the terminal guidance (Decision 19).
* **Design log:** 22 decisions with alternatives in [docs/DECISIONS.md](docs/DECISIONS.md); defence notes in
  Albanian in [docs/MBROJTJA.md](docs/MBROJTJA.md).

![the submitted rover on map 3, scenario 2](docs/img/rover_animation_map3_sc2.gif)

*The submitted rover in the official simulator (map 3, scenario 2; `scripts/rover_animation.py`). The line
has the colour of the active form; the frame on the right marks that form, and the dots below show how fast
it drives on the terrain under it. The rover crosses a canyon here and changes its form 18 times.*

**Contents:** [1 Problem](#1-problem-definition) · [2 Why it is hard](#2-why-the-problem-is-hard) ·
[3 Algorithms](#3-algorithms) · [4 Experiments](#4-experiments-and-results) · [5 Conclusions](#5-conclusions) ·
[6 Limitations](#6-limitations-and-threats-to-validity) ·
[Tools](#tools-used) · [Layout](#repository-layout) · [Reproducing](#reproducing-the-results)

## Quick start
```bash
python tasks.py start     # data, tests, first run, charts, report, progress
python tasks.py test      # unit tests
python tasks.py run       # all algorithms -> results/metrics.csv + submission JSON
python tasks.py plots     # charts
python tasks.py check     # progress against docs/REQUIREMENTS.md
python scripts/check_submission.py   # official udp.fitness of the submission file -> 2.123711 (~20 s)
```
`tasks.py start` creates a `.venv`; afterwards run everything with its Python (on Windows
`.venv\Scripts\python tasks.py test`). The recorded rover runs can be watched offline in
`docs/viewer/rover_viewer.html` (open it in a browser).

## Report

### 1. Problem definition
**Input.** 6 height maps of Mars (8-bit images, blurred by the official code) and 30 scenarios
(5 per map), each a landing site $L$ and a sample position $A$.

**Decision vector** $x \in \mathbb{R}^{19126} \times \mathbb{Z}^{7}$ (19 133 genes):

| block | genes | meaning |
|---|---|---|
| 4 masks $F^{(0..3)}$ | 484 | 11×11 terrain shape each rover form is fast on, values in $[-100,100]$, centre $>0$ |
| 146 biases + 18 496 weights | 18 642 | controller network: state → 40 (h1); 89×89 terrain → conv 8@11×11 → pool → conv 16@4×4 → pool → 256; h1 + conv → 40 (h2) → 40 recurrent (h3) → 2 outputs |
| 7 integers | 7 | pooling type ×2, activation function ×5 |

**Simulation (per scenario, at most 500 steps).** The rover starts in form 0 facing east. Every step the
network gets the 89×89 terrain around the rover, its state (previous speed factor, cooldown, angle to the
sample $/\pi$, relative distance, heading, one-hot form) and its previous h3, and outputs a turn
$\omega \in [-\pi/4, \pi/4]$ and a morph command $m$. The speed factor is
$\nu = V(F^{(\text{form})}, T) \in [0,1]$, where $T$ is the 11×11 terrain under the rover rotated to its
heading; $r \leftarrow r + 11\,\nu\,(\cos\alpha, \sin\alpha)$. If $m>0$ and the cooldown is 0 the rover takes
the form with the highest $V$ on $T$; a real change starts an 8-step cooldown. A scenario ends when the rover
is within 6 px of the sample, leaves the map, or after 500 steps.

**Objective (minimise).**
$$f(x) = \frac{1}{30}\sum_{s=1}^{30} \frac{T_s}{T_{\min,s}}\left(1 + \frac{d_s}{d_{0,s}}\right),
\qquad T_{\min,s} = \frac{d_{0,s}}{11},$$
so $f = 1$ would mean every rover drives in a straight line at full speed, and a rover that never arrives
pays $500/T_{\min}$ times up to 2.

**The 30 instances** (`scripts/maps_overview.py`): six height maps of 2 800 × 2 800 or 2 800 × 3 154 px, five
(landing site, sample) pairs each, 245 to 3 482 px apart in a straight line. The dashed line is the area the
official code allows (52 px from the edge); the sample of map 5/5 lies 1.6 px outside it (see Decision 19).
The routes drawn are those of the final solution: 27 of 30 reach the sample; 2/1, 3/3 and 6/5 run out of time.

![the six maps](docs/img/maps.png)

### 2. Why the problem is hard
1. **Size of the search space.** 19 126 real genes plus 7 integers; any grid with only 2 values per gene has
   $2^{19133}$ points. Exhaustive search, branch and bound or dynamic programming are out of the question.
2. **Black box, not differentiable.** The objective goes through `argmax` (form choice), thresholds (morph,
   arrival, leaving the map), rounding of positions and an image rotation. There is no useful gradient.
3. **Expensive evaluation.** One fitness value = up to 30 × 500 network passes: ~29 s sequentially, ~9 s on
   8 cores with our parallel evaluator. 1 000 evaluations already take 2.5 hours.
4. **Almost everything is useless.** A random chromosome almost never steers towards the sample
   (random search: f ≈ 9.4). The good region is tiny and must be *constructed*, not sampled.
5. **Coupling through time.** Masks, morph timing and steering interact: a morph locks the form for 8 steps,
   so the best form *now* can be the wrong form for the next 50 pixels.

Our answer is therefore a mix of **design** (put structure into the network by hand), **cheap surrogate
models** of the expensive simulation, and **heuristic search** (k-means, evolution strategies, a genetic
algorithm) on small, meaningful parts of the vector.

### 3. Algorithms
Notation: $n = 19\,133$ genes, $S$ scenarios, $T \le 500$ steps, $c$ = cost of one network pass,
$N$ terrain patches, $k = 4$ forms, $L$ = total path length in pixels, $E$ = number of evaluations.

Overview of the whole pipeline (diagrams of our own algorithms: `scripts/diagrams.py`, Mermaid source in
[docs/img/diagrams.md](docs/img/diagrams.md)):

![pipeline](docs/img/diag_pipeline.png)

#### 3.1 Random search (baseline) — `algorithms.random_search`
```
best ← none
while time left:
    x ← uniform sample in the official bounds (integers rounded)
    if f_subset(x) < f_subset(best): best ← x
return best
```
Time $O(E \cdot S \cdot T \cdot c)$, space $O(n)$.

![random search](docs/img/diag_random_search.png)

#### 3.2 Hand-designed steering controller — `controller.steering_chromosome`
```
x ← zeros; all activations ← Hard-Tanh (identity on [-1, 1])
W_h1[0, angle_input] ← 1; W_h1_h2[0, 0] ← 1; W_h2_h3[0, 0] ← 1; W_out[1, 0] ← gain (= 4)
greedy:    b_out[0] ← +1                                   (always ask to morph)
threshold: wire efficiency the same way; W_out[0, 1] ← -10; b_out[0] ← 10·θ   (morph only if v_prev < θ)
```
Result: $\omega = \mathrm{clip}(\text{angle error}, \pm\pi/4)$, a proportional controller.
Time $O(n)$ to build, no search.

![controller](docs/img/diag_controller.png)

#### 3.3 Velocity k-means for the masks — `masks.velocity_kmeans`, `masks.refine_es`
```
P ← terrain patches every 4 px on the 30 straight paths (rotated to the heading)
F ← k-means++ seeds from P (far = slow under the forms chosen so far)
repeat until labels stop changing:
    label(p) ← argmax_i V(F_i, p)                 # assignment
    F_i ← mean{p : label(p) = i}                  # update
    keep F if C(F) = mean_p 1 / max_i V(F_i, p) is the best so far
best of 10 restarts, then (1+1)-ES on C (see 3.5)
```
One cost evaluation $O(k N \cdot 121)$; k-means $O(R \cdot I \cdot k N \cdot 121)$ for $R$ restarts and
$I$ iterations; space $O(kN)$.

![velocity k-means](docs/img/diag_velocity_kmeans.png)

#### 3.4 Fast 1-D simulator — `fastsim.run_track`
```
pos ← 0; form ← 0; cooldown ← 0; v_prev ← 0
for step = 0 .. 499:
    v ← V(F_form, patch at round(pos))
    if cooldown = 0 and v_prev < θ:
        new ← argmax_i V(F_i, patch); if new ≠ form: cooldown ← 9; form ← new
    if cooldown > 0: cooldown ← cooldown − 1
    v_prev ← v; pos ← pos + 11·v
    if length − pos ≤ 6: return step / T_min
return (1 + remaining/length) · 500 / T_min
```
Pre-computing the tracks costs $O(L)$ view extractions once; one evaluation costs $O(kL \cdot 121 + S T)$.
~120 ms instead of ~9 s; later ~30 ms, because the terrain-only part of the velocity function (patch norms
and unit patches) is computed once per track and cached (`Track.velocities`), leaving only the k × N dot
products per evaluation; then ~23 ms, because the replay loop runs on Python lists instead of numpy scalars
(same IEEE arithmetic, identical results). Every morph policy we study only changes *when* the rover asks to morph, so they
all run on this one loop: `run_track(..., gate=G)` adds the condition `G[form, p]` (a precomputed bool
array), e.g. the look-ahead rules of Decision 14 are gates, not separate simulators.

![fast simulator](docs/img/diag_fastsim.png)

#### 3.5 (1+1) Evolution Strategy with the 1/5 rule — `optimizers.one_plus_one_es`
```
x ← x0; σ ← σ0
while budget left:
    y ← clip(x + σ·N(0, I))
    if f(y) ≤ f(x): x ← y; σ ← σ · 1.5^(1/4)
    else:           σ ← σ · 1.5^(−1/16)
```
Time $O(E \cdot (n + \text{cost}(f)))$, space $O(n)$.

![(1+1)-ES](docs/img/diag_es_one_fifth.png)

#### 3.6 Genetic algorithm — `optimizers.genetic_algorithm`
```
population ← x0 + 15 mutated copies
while budget left:
    next ← the 2 best (elitism)
    while |next| < 16:
        a, b ← tournament(3), tournament(3)
        child ← uniform crossover(a, b); mutate 10 % of genes with σ·N(0,1)
        next ← next ∪ {child}
    population ← next
```
Time $O(G \cdot P \cdot (n + \text{cost}(f)))$, space $O(P \cdot n)$.

![genetic algorithm](docs/img/diag_genetic.png)

#### 3.7 Multi-fidelity tuning — `algorithms.tune_official`
Coarse search (3.5/3.6) on the fast simulator, then a (1+1)-ES on 6 numbers
$[\theta, \text{gain}, s_0..s_3]$ ($s_i$ scales mask $i$) with the exact official objective.
Time $O(E \cdot S \cdot T \cdot c)$ with small $E$ (tens), space $O(n)$.

![multi-fidelity](docs/img/diag_multi_fidelity.png)

#### 3.8 Dijkstra lower bound for steering — `pathplan.corridor_bound`, `pathplan.dijkstra`
```
nodes ← grid points every 8 px within 100 px of the segment landing → sample
for every node u and heading h ∈ 8 directions: speed[u, h] ← max_i V(F_i, terrain at u rotated to h)
cost(u → u + h) ← length(h) / (11 · speed[u, h])            # free morphing
dist[start] ← 0; heap ← {(0, start)}
while heap: (d, u) ← pop min; skip if done; mark done; stop at goal
    for each neighbour w: if d + cost(u, w) < dist[w]: dist[w] ← d + cost(u, w); push (dist[w], w)
```
Time O(V) view extractions + O((V + E) log V) for Dijkstra (E = 8V), space O(V).

![Dijkstra bound](docs/img/diag_dijkstra_bound.png)

#### 3.9 Dynamic programme for the morph timing — `fastsim.optimal_schedule_steps`
```
steps[p, form, c] for pixel p, form, cooldown c ∈ 0..8;  steps = 0 when length − p ≤ 6
for p from the end of the track down to 0:          # p' = p + round(11 v) > p, so p' is already known
    for every form and c:
        p' ← p + round(11 · v[form, p])
        if c > 0: steps[p, form, c] ← 1 + steps[p', form, c − 1]
        else:     steps[p, form, 0] ← 1 + min(steps[p', form, 0],                       # keep the form
                                              steps[p', best(p), 8] if best(p) ≠ form)   # morph
return steps[0, form 0, 0]
```
Time and space O(L · k · 9).

![DP morph timing](docs/img/diag_dp_morph.png)

#### 3.10 DAgger: imitation of the Dijkstra oracle — `imitation.py`
```
D ← (view, state, oracle turn) along runs steered by the oracle
repeat R rounds:
    train the free weights on D: mini-batch Adam on mean (network turn − oracle turn)²   (wires frozen)
    run the network in the official simulator; label every visited state with the oracle turn; D ← D ∪ new
return the round with the best official fitness
```
Time O(R · (S · T · c + epochs · |D| · c_train)), space O(|D| · 89²).

![DAgger](docs/img/diag_dagger.png)

#### 3.11 Random-feature morph policy — `morphpolicy.py`
```
random fixed conv + hidden weights such that φ(view) = h3[2..39] depends on the terrain only
precompute φ at every pixel of every track
morph ⇔ w·φ(view) − c · efficiency_prev + b > 0
optimise (w, c, b) ∈ R^40 with the (1+1)-ES on the fast simulator (or on the official one, Decision 10)
```
Feature tracks O(L) view extractions; one fast evaluation O(L · 38 + S · T); space O(L · 38).

![random-feature policy](docs/img/diag_random_features.png)

#### 3.12 Trust-region model management — `trustregion.py`
The fast simulator is only trustworthy close to the chromosome whose path it was recorded on (Decision 12),
so it is only searched inside a box around that chromosome, and the box adapts to how good the predictions are.
```
x ← start; f_x ← f(x)                                         (f = official fitness, 30 scenarios)
repeat until the time is up:
    m ← fast simulator on rollout tracks recorded with x      (model exact near x)
    u* ← (1+1)-ES on m(x + scale·u), |u_i| ≤ r                (cheap: inner_evals model calls)
    y ← x + scale·u*;  predicted ← m(x) − m(y);  actual ← f_x − f(y)
    if actual > 0:  x ← y;  if actual / predicted ≥ 0.75: r ← min(2r, r_max)
    else:           r ← r / 2
```
Never worse than the start (only verified improvements are accepted). Time per round
O(S · (T · c + L/res) + inner_evals · cost(m) + S · T · c); space O(n + Σ L/res · 121).

![trust region](docs/img/diag_trust_region.png)

#### 3.13 Exact Mann-Whitney test by dynamic programming — `stats.mann_whitney_p`, `stats.u_counts`
Used to compare stochastic optimisers over seeds (Decision 15). Under "no difference" every split of the
pooled n + m results into groups of n and m is equally likely; the p-value is the share of splits whose
statistic U (pairs a_i < b_j) is at least as extreme as the observed one.
```
u_counts(n, m):                                  # how many splits give U = 0, 1, ..., n·m
    if n = 0 or m = 0: return [1]
    f ← u_counts(n−1, m)                          # largest value in sample a: adds 0 pairs
    g ← u_counts(n, m−1) shifted right by n       # largest value in sample b: adds n pairs
    return f + g                                  (memoised)
p = Σ counts[u] over |u − nm/2| ≥ |U − nm/2|  /  C(n+m, n)
```
Time and space O(n²m²) instead of O(C(n+m, n)·n·m) for enumerating the splits (used only when there are
ties). Measured: slope 4.1–4.3 on log-log for n = m, versus ×4.4–4.8 per extra run for enumeration (4.4).

#### 3.14 Terminal guidance — `controller.add_terminal_offset` (Decision 19)
The controller always turns straight towards the sample. On map 5/5 the sample lies 1.6 px *outside* the area
the official code allows, so a straight approach crosses the border just before it reaches the 6 px radius.
Close to the sample the rover should therefore aim a little *beside* it and arrive on a curve. Only one input
tells the network "close": the relative distance d/d0 (d0 = distance at the start). A free neuron of layer 1
switches the offset on:
```
near  = hardtanh(100 · (r − d/d0))             # −1 far away, +1 close, ramp over d/d0 ∈ [r − 0.01, r + 0.01]
h2[0] = angle/π + c · (near + 1)/2              # c = offset / 180°, added onto the angle wire of layer 2
out[1] = gain · h2[0]                           # the controller drives this to 0:
                                                # the heading is held `offset` degrees beside the sample
choose (r, offset): grid, stage 1 on map 5/5 only, stage 2 (the hits) on all 30 scenarios
```
Far from the sample (near = −1) the network is unchanged. Building the rule: time O(n) (copy of the
chromosome), 4 genes written; no extra cost per step. The grid search costs G single-scenario runs plus
H · 30 runs for the H hits, O((G + 30 H) · T · c). Result: every offset from −8° to −25° (towards the inside of the
border) collects the sample at every radius tried, every positive offset misses it; the best grid point, r = 0.008 and −14°, gives
2.1393 → **2.1253** with no scenario worse.

![terminal guidance](docs/img/diag_terminal_guidance.png)

![terminal guidance: last steps and grid](docs/img/terminal_guidance.png)

*(a) The last 13 steps on map 5/5: without the rule the rover crosses x = 2748 inside the sample radius and the
run ends as "left the area"; with the rule it bends slightly and stops inside. (b) The coarse grid
(`scripts/terminal_guidance.py --plot`): offsets from −5° to −25° collect the sample at every radius, positive
offsets never do; the larger the radius and the offset, the more the other 29 routes suffer.*

### 4. Experiments and results
All numbers are the official fitness (mean over the 30 scenarios, lower is better, 1.0 = ideal), measured on
a laptop with 8 logical cores. Design log with all details: [docs/DECISIONS.md](docs/DECISIONS.md).

#### 4.1 Progress of the solution
| step | what changed | official fitness |
|---|---|---|
| official example chromosome | — | 7.985 |
| random search (60 s) | uniform samples in the bounds | 9.356 |
| hand-designed controller | steer straight to the sample, all-ones masks | 2.685 |
| velocity k-means masks | 4 forms = clusters of terrain patches | 2.228 |
| + (1+1)-ES on the surrogate | travel-time surrogate optimised directly | 2.207 |
| + morph threshold, GA on the fast simulator | morph only when slow (θ ≈ 0.35) | 2.167 |
| + official fine tuning (6 parameters) | multi-fidelity (1+1)-ES, 299 evaluations | 2.140 |
| + long official ES (44 parameters) | incl. random-feature morph read-out, ~290 evaluations | 2.139 |
| + terminal guidance (Decision 19) | aim 14° beside the sample when d/d0 < 0.018 | 2.1253 |
| + second official ES (Decision 22) | the 44 parameters of Decision 10 again, 60 min, 606 evaluations | **2.1237** |
| (third official ES, Decision 22) | same 44 parameters, 120 min, σ 0.3, 1 448 evaluations: no improvement | 2.1237 |

**Ablation** (`scripts/ablation.py`, Decision 17): the opposite view: start from the 2.139 solution (before the terminal
guidance of Decision 19, which only changes the last steps of a route) and switch off *one* component, everything else unchanged (official fitness, all 30 scenarios).

> **Note on the word "submitted" in this part.** The ablation, sensitivity, θ × gain grid and selection-effect
> studies below were run on the 2.1393 solution, which was the submission at that time (Decision 10), and
> their figures and tables call it "submitted". The final submission (2.1237) adds the terminal guidance
> (Decision 19) and a second official ES over the same 44 parameters (Decision 22); the studies describe the
> landscape around that earlier point, and we did not repeat them (several hours of official evaluations).

| switched off / reset | fitness | change |
|---|---|---|
| nothing (submitted) | 2.1393 | — |
| random-feature morph read-out (38 weights → 0) | 2.1393 | 0 |
| tuned θ → 0.35 from the GA | 2.1483 | +0.009 |
| searched forms → k-means + surrogate-ES forms | 2.1707 | +0.032 |
| steering gain × 0.5 / × 2 | 2.1831 / 2.2103 | +0.044 / +0.071 |
| threshold → morph whenever allowed | 2.2171 | +0.078 |
| morphing → never morph | 2.5226 | +0.383 |
| forms → all-ones masks | 2.6843 | +0.545 |

The forms matter most, then morphing at all, then *when* to morph. The read-out searched in the last stage has
no effect (its weights stayed at |w|₁ = 0.01); the last 0.001 came from θ, the gain and the mask scales.

![ablation](docs/img/ablation.png)

Per scenario the picture is mixed: morphing matters most on maps 3–5 (up to +1.57 on map 5/4 without it), but
never morphing is better in 6 of 30 scenarios, and the greedy rule even collects the missed sample of map 5/5;
one chromosome has to be the best *compromise* over all 30.

![ablation per scenario](docs/img/ablation_scenarios.png)

**Sensitivity** (`scripts/sensitivity.py`): the official fitness along one parameter, all others as
submitted. θ has a real valley (≈ 2.145 for θ ∈ [0.333, 0.353]); the gain has none: a 2 % change already
gives 2.172, and the whole line jumps between 2.159 and 2.195. The submitted point is a narrow pit that the
ES found among hundreds of evaluations. Its score is exact (fixed scenarios, deterministic simulation),
but a typical point of the same structure scores about 2.15–2.18.

![sensitivity](docs/img/sensitivity.png)

Zoomed in (`scripts/pit_grid.py`, θ × gain, 49 evaluations), the pit is a narrow trench along θ at gain
3.96–3.97, ≈ 0.03 wide; the best of the 49 combinations is the submission itself, so a joint search of the two
parameters finds nothing deeper.

![pit grid](docs/img/pit_grid.png)

The four mask scales (the other parameters of the official tuning, `sensitivity.py --scales`) show the same:
a 1 % change of any one of them costs 0.013–0.034, so the submission is a pit in all six tuned directions, and
nearby points score clearly worse (2.177 on average, below).

![sensitivity of the mask scales](docs/img/sensitivity_scales.png)

**Luck or search?** (`scripts/selection_effect.py`) 300 random points around the submission (all six
parameters perturbed together) score 2.177 ± 0.0085, none below 2.153. Order statistics give the expected best
of n independent draws, μ + σ · E[min of n N(0, 1)]: 2.150 even for n = 750, the official evaluations we spent
(the model fits: best of the 300 samples 2.1529, predicted 2.1521). The submission is 4.4 σ below the mean,
so it is not just the luckiest ticket: the ES followed real structure
(the θ valley and the gain trench: the 14 trench points of the grid above average 2.146, better than
the best of 750 random draws) to a pit that random sampling would practically never hit.

![selection effect](docs/img/selection_effect.png)

Training on a subset of 6 scenarios over-fits (subset 2.248 → 2.213, the other 24 get worse 2.147 → 2.162;
Decision 11), so the final tuning always uses all 30 scenarios.

#### 4.2 Algorithm comparison on the fast simulator (masks + θ, 3 000 evaluations, same start)
| method | fast cost | official fitness |
|---|---|---|
| random search | 2.138 (no improvement) | 2.177 |
| (1+1)-ES | **2.108** | 2.177 |
| genetic algorithm | 2.133 | **2.167** |

**Over several seeds** (`scripts/compare_seeds.py`: 10 runs per method, 2 000 evaluations each, same start):

| method | final fast cost, mean ± std | best | worst |
|---|---|---|---|
| random search | 2.1382 ± 0.0000 | 2.1382 | 2.1382 |
| (1+1)-ES | **2.1139 ± 0.0037** | 2.1075 | 2.1205 |
| (1+1)-ES with step-size restarts | 2.1196 ± 0.0049 | 2.1130 | 2.1255 |
| genetic algorithm | 2.1320 ± 0.0052 | 2.1214 | 2.1376 |

The exact Mann-Whitney rank test (`src/stats.py`; the exact U distribution comes from a dynamic programme,
so 10 + 10 runs need no enumeration of the 184 756 splits) gives p = 1.1·10⁻⁵ for every pair of ES, GA and
random search — the smallest p-value possible with 10 + 10 runs: the ranking ES < GA < random search holds in
every single run. Random search never
improves on the start (in 485 dimensions a random box sample is almost never better); the ES gains most in
its first ~500 evaluations, after which the 1/5 rule has shrunk its step size and it stagnates. Resetting the
step size when it gets too small (`restart_below = 0.05`) helps on the Rastrigin test function, but *not*
here: it is significantly *worse* than the plain ES (2.1196 vs 2.1139, p = 0.029), though still better
than the GA (p = 0.0003): on this rough landscape
the large steps after a restart mostly waste evaluations far from the good point.

![seeds](docs/img/compare_seeds.png)

![Mann-Whitney DP](docs/img/diag_mann_whitney_dp.png)

The same gap appears with the higher-fidelity rollout tracks (terrain every 0.25 px along the real path):
they reproduce the official fitness of the tuned solution almost exactly (2.1390 vs 2.1403), yet an ES on
them lowers the surrogate to 2.111 while the official fitness rises to 2.184 (Decision 12). A surrogate that
is accurate *at* one solution is not accurate *around* it in a chaotic system, so every shape change of the
final solution was verified on the official simulator.

Even restricting the surrogate to a small trust region does not help (Decision 13): over 5 rounds with the
radius halved from 5 % to 0.3 % every proposal was rejected. The reason is measured in the figure below:
changing every gene by only 0.01 % already moves the official fitness by 0.002–0.003, and all 18 random
perturbations made the tuned solution worse. The objective is piecewise constant on a very fine scale
(pixel rounding, argmax, thresholds), so no local model can predict it.

![roughness](docs/img/roughness.png)

#### 4.3 Bounds: how far could we still go?
| model (all 30 scenarios) | value |
|---|---|
| straight path, best form always available (no cooldown) | 1.50 |
| Dijkstra path, no cooldown | 1.28 |
| official rover following the Dijkstra path (oracle) | 1.887 |
| straight path, optimal morph timing (DP, `scripts/dp_bound.py`) | 1.835 |
| straight path, our threshold policy | 2.153 |

The two big remaining sources of loss are the morph cooldown and steering through slow terrain; both need
decisions based on the terrain *ahead*. Our attempts to learn them (imitation learning, Decision 8;
random-feature morph policy, Decision 9) have not beaten the hand-designed controller yet.

#### 4.3a The submitted rover, scenario by scenario, and pictures of its runs

**Best solution, every scenario** (`scripts/per_scenario.py`; score = (1 + d/d0) · T/T_min, mean = 2.1237):

<details><summary>table of the 30 scenarios</summary>

| map | scenario | T_min (steps) | reached | T / T_min | d / d0 | score |
|---|---|---|---|---|---|---|
| 1 | 1 | 139 | yes | 2.045 | 0.000 | 2.045 |
| 1 | 2 | 168 | yes | 2.091 | 0.000 | 2.091 |
| 1 | 3 | 183 | yes | 1.963 | 0.000 | 1.963 |
| 1 | 4 | 229 | yes | 1.830 | 0.000 | 1.830 |
| 1 | 5 | 198 | yes | 1.478 | 0.000 | 1.478 |
| 2 | 1 | 316 | no | 1.583 | 0.396 | 2.210 |
| 2 | 2 | 127 | yes | 2.095 | 0.000 | 2.095 |
| 2 | 3 | 180 | yes | 2.050 | 0.000 | 2.050 |
| 2 | 4 | 188 | yes | 2.447 | 0.000 | 2.447 |
| 2 | 5 | 84 | yes | 2.584 | 0.000 | 2.584 |
| 3 | 1 | 159 | yes | 2.296 | 0.000 | 2.296 |
| 3 | 2 | 70 | yes | 2.651 | 0.000 | 2.651 |
| 3 | 3 | 317 | no | 1.580 | 0.138 | 1.798 |
| 3 | 4 | 142 | yes | 2.056 | 0.000 | 2.056 |
| 3 | 5 | 51 | yes | 2.529 | 0.000 | 2.529 |
| 4 | 1 | 119 | yes | 2.160 | 0.000 | 2.160 |
| 4 | 2 | 22 | yes | 3.144 | 0.000 | 3.144 |
| 4 | 3 | 137 | yes | 1.685 | 0.000 | 1.685 |
| 4 | 4 | 65 | yes | 2.382 | 0.000 | 2.382 |
| 4 | 5 | 23 | yes | 1.419 | 0.000 | 1.419 |
| 5 | 1 | 163 | yes | 2.117 | 0.000 | 2.117 |
| 5 | 2 | 103 | yes | 2.503 | 0.000 | 2.503 |
| 5 | 3 | 123 | yes | 1.932 | 0.000 | 1.932 |
| 5 | 4 | 139 | yes | 2.199 | 0.000 | 2.199 |
| 5 | 5 | 197 | yes | 2.135 | 0.000 | 2.135 |
| 6 | 1 | 186 | yes | 2.415 | 0.000 | 2.415 |
| 6 | 2 | 98 | yes | 2.129 | 0.000 | 2.129 |
| 6 | 3 | 191 | yes | 1.458 | 0.000 | 1.458 |
| 6 | 4 | 170 | yes | 1.140 | 0.000 | 1.140 |
| 6 | 5 | 213 | no | 2.350 | 0.179 | 2.771 |

</details>

**All 30 paths of the submitted rover** (`scripts/rover_paths.py`; recorded with the official `Record` class
inside `udp.run_single_scenario`, so the picture *is* the official run: the recorded scores average exactly
2.123711). The colour of the line is the active form. The rover drives almost straight, because the
controller always turns towards the sample; the colour changes show where it morphs (25 times per run on
average). The three misses are visible: on map 2/1, map 3/3 and map 6/5 the rover is still on its way when
the 500 steps run out. These pictures also found the map 5/5 problem: before Decision 19 the rover came within
2 px of that sample but crossed the border of the allowed area first (the run ended at step 424 as "left the
area", `RoverPath.outcome`); with the terminal guidance it stays inside (x = 2746.7 ≤ 2748) and collects it.

![all 30 rover paths](docs/img/rover_paths.png)

**How often is the rover in its fastest form?** While recording, `trajectories.record` also evaluates the
official `velocity_function` of all four forms on the terrain of every step (the active form's value is
exactly what `Record` stores; tested). Over the 8 958 steps of the 30 runs the rover drives in the fastest
form on only **44.6 %** of the steps (per run 27 % to 87 %); its mean speed factor is 0.482, and 0.698 if
it were always in the fastest form. That second number is not reachable: a morph locks the form for 8
steps, and the reachable optimum is the DP schedule of section 4.3 (Decision 14). With the forms fixed, the
whole gap comes from *when* the rover morphs (a morph always gives the fastest form for the terrain below),
and part of it is unavoidable because of the cooldown. The replay page shows these speeds step by step.
`scripts/form_speeds.py` splits the lost speed (0.216 per step) by cause, with the cooldown read from the
recorded forms (`RoverPath.locked_steps`): **73 %** is lost on steps where a morph is forbidden because the
form changed in the 8 steps before, 17 % on the step of a morph itself (the official code computes the speed
before the morph), and only **10 %** on steps where a morph was allowed and the network did not ask for one.
The same script asks whether each of the 753 form changes paid off (new minus old form speed, summed over
the steps until the next change, on the positions of the real run): **64 %** did, **36 %** did not; the bad
ones cost 0.058 speed factor per step, about 12 % of the mean speed. A morph decision that could tell
these apart in advance is exactly the look-ahead of Decision 14 (−10 % in the fast simulator).

**Interactive replay:** [docs/viewer/rover_viewer.html](docs/viewer/rover_viewer.html) (`scripts/rover_viewer.py`) is
one offline HTML file: download it and open it in a browser (GitHub shows only its source). Pick any of the
30 scenarios, press Play or drag the slider; the page shows the path in the colours of the forms, the active
form, the speed factor, the speed each of the four forms would have had on the same terrain (bars, ★ =
fastest), the share of steps driven in the fastest form, the distance to the sample and how the run ended (keys: Space, ←/→, G, N/P; listed
on the page). The address `rover_viewer.html#25-420` opens scenario 25 (map 5/5) at step 420. A second
group in the list, *new scenarios (never tuned on)*, holds 12 of the held-out scenarios of section 4.6 (the first two per map of the
official-length set, recorded with the same official simulator, entries 31–42): there the same rover can be
watched on routes it has never seen (10 of the 12 reached; on map 4 · new 1 the 500 steps end 84 px short of
the sample after crossing the canyon, and on the 3 190 px route of map 3 · new 2 they end 518 px short).
The box *compare with the starting solution* adds a dark grey rover: the same controller with all four forms
set to ones (the first row of the progress table, fitness 2.685) on the same scenario, so the two runs can be
watched side by side (`rover_viewer.html#12-0-g` opens map 3/2 with it: 280 steps against 186). On the 12
new scenarios the difference is smaller and mixed: mean 1.87 against 1.97, the submission better on 6 of the
12. This is the picture of section 4.6: from the starting solution to the submission the score drops by 0.56
on the official 30 scenarios but by 0.18 on the 60 new ones (2.085 → 1.904, official lengths).

<details><summary>animation of map 5, scenario 5 (the sample just outside the allowed area, collected with the terminal guidance)</summary>

![map 5, scenario 5](docs/img/rover_animation_map5_sc5.gif)

</details>

**What the steps changed, seen on the route (`scripts/stage_paths.py`):** the same three scenarios driven by
the solution after four steps of the progress table. The routes are almost identical, because every stage
steers towards the sample; what the forms and the switching rule change is the *speed* along the route. On
map 3/2 the all-ones forms need 280 steps and the submission 186; on map 5/4 the all-ones rover runs out of
time 155 px short; on map 5/5 the GA stage comes within 2 px of the sample at step 424 but outside the allowed
area (the official code checks the border first), which the terminal guidance (Decision 19) repairs.

![stages on the same scenarios](docs/img/stage_paths.png)

The first and the last of these runs at the same time on map 3/2 (`scripts/race_animation.py`; dark grey,
dashed: the starting solution with all-ones forms):

![race on map 3, scenario 2](docs/img/race_map3_sc2.gif)

**Best solution — the 4 forms and the routes (scenario 1 of every map; purple dashed = Dijkstra plan, dots coloured
by the active form):**

![forms](docs/img/forms.png)
![trajectories](docs/img/trajectories.png)

#### 4.3b The value of looking ahead (Decision 14)
If the morph decision could compare the current form with the best form over the next ~32 px of terrain, the
fast-simulator score would drop from 2.153 to **1.934** (−10 %, 70 % of the gap to the perfect schedule).
The network's view (±44 px) contains that terrain, but a linear read-out of view features cannot compute
per-form speeds: the best rule of that kind reaches only 2.129–2.159. Even a rule that uses the current
form (known to the network) fails in practice: the speed of the asymmetric forms depends on the heading, but
the view is not rotated, so even oracle features of the view predict it with R² < 0 for 3 of the 4 forms.
Making the forms rotation-symmetric removes the heading problem but costs too much: the best radial forms
score 2.293 (vs 2.153), one of them is best on 78 % of the terrain and look-ahead gains nothing (Decision 16).
This is the main direction for future work.

![look-ahead](docs/img/lookahead.png)

#### 4.4 Theory vs measured running time
`scripts/scaling.py` times our building blocks for growing inputs and fits the slope of log(time) vs
log(size) (slope 1 = linear; ranges over three runs — small inputs take micro- to milliseconds, so timer noise matters). 

![scaling](docs/img/scaling.png)


| block | claimed complexity | measured slope | comment |
|---|---|---|---|
| `masks.velocity_matrix` (N patches) | O(k·N·121) | 1.06–1.36 | linear; above slope 1 when the (N, 121) temporaries outgrow the CPU cache |
| `masks.velocity_prepared` (terrain part cached) | O(k·N·121) | 1.08 | same order, **~11× smaller constant** at N = 32 000 (5.8 ms vs 67 ms): no (N, 121) temporaries |
| `fastsim.run_track` (L pixels) | O(k·L + min(L/v̄, T)) | 0.96–1.28 | linear; after the 500-step cap the loop stops growing and only the vectorised O(k·L) set-up remains (grey crosses; ~0.1 µs per pixel) |
| `fastsim.optimal_schedule_steps` (L pixels) | O(L·k·9) | 0.92–1.09 | linear, as the DP table has L·k·9 cells |
| `pathplan.dijkstra` (V nodes, 8V edges) | O((V+E) log V) | 1.02–1.12 | the log factor is too small to see in this range |
| official evaluation (S scenarios, 1 process) | O(S·T·c) | 1.00–1.01 | ~1.2 s per scenario; 8 processes: 30 scenarios in ~9 s |
| `stats.u_counts` (DP, n = m) | O(n²m²) = O(n⁴) | 4.13–4.26 | the table has n·m cells per (n, m) sub-problem (`scripts/stats_scaling.py`) |
| Mann-Whitney by enumeration (n = m) | O(C(2n, n)·n²) | ×4.4–4.8 per +1 in n | exponential: a straight line on a log-linear plot; n = 9 takes 19 s, the DP under 1 ms |

![Mann-Whitney scaling](docs/img/stats_scaling.png)

#### 4.5 Automatic results table (`python tasks.py run --budget 60`)
How to read it:
* every algorithm had a 60 s budget; `fitness` is the official `udp.fitness` of its result;
* `evaluated` counts what each method evaluates: official evaluations on 6 scenarios (random search),
  surrogate or fast-simulator evaluations (k-means, ES, GA), plus official evaluations (multi-fidelity);
* random search managed only 2 samples: starting the worker pool (each process loads the 6 maps) takes most
  of the 60 s, and random rovers never arrive, so every scenario runs all 500 steps;
* `multi_fidelity` with 60 s reaches 2.180; with 25 minutes (Decision 5) the same method reaches 2.140, and
  the long official ES (Decision 10) 2.139, later improved to the submitted 2.1237 (Decisions 19, 22);
* the charts under the table are drawn by VSI and are generic. In the convergence chart one line holds the
  values of three *different* objectives in turn (the k-means surrogate travel time ≈ 1.46, then the
  fast-simulator cost, then the official fitness ≈ 2.2), so a step upwards is a change of objective, not a
  worse solution; the real convergence comparison is in 4.2 (`compare_seeds.png`). The three scaling charts
  have one instance, hence one point per algorithm; the scaling study is in 4.4.
<!-- vsi:results:start -->
_Generated by VSI on 2026-12-03 from `results/metrics.csv`._

| instance | algorithm | seconds | peak_mb | evaluated | pruned | pruned_pct | fitness |
|---|---|---|---|---|---|---|---|
| morphing-rovers | official_example | 0.0029 | 0.16 | 1 | 0 | 0 | 7.985 |
| morphing-rovers | random_search | 65.79 | 1.175 | 2 | 0 | 0 | 10.04 |
| morphing-rovers | hand_designed | 0.0006 | 0.153 | 1 | 0 | 0 | 2.685 |
| morphing-rovers | velocity_kmeans | 92.29 | 34.5 | 1603 | 0 | 0 | 2.206 |
| morphing-rovers | es_fastsim | 102.3 | 57.37 | 863 | 0 | 0 | 2.197 |
| morphing-rovers | ga_fastsim | 80.46 | 57.37 | 950 | 0 | 0 | 2.188 |
| morphing-rovers | multi_fidelity | 116.6 | 57.37 | 653 | 0 | 0 | 2.18 |

![convergence_morphing-rovers](docs/figures/convergence_morphing-rovers.png)
![quality_fitness](docs/figures/quality_fitness.png)
![scaling_evaluated](docs/figures/scaling_evaluated.png)
![scaling_peak_mb](docs/figures/scaling_peak_mb.png)
![scaling_seconds](docs/figures/scaling_seconds.png)
<!-- vsi:results:end -->

#### 4.6 Held-out scenarios: which improvements generalise? (Decision 20)
Every number above was tuned on the same 30 official scenarios. To see how much of each step is real skill,
`src/heldout.py` draws **60 new scenarios** (10 per map, random landing site and sample in the allowed area,
250–3 500 px apart like the official ones) and runs the *unchanged* official simulator on them (it writes the
new positions into the official scenario table, runs `run_single_scenario`, and restores the table; a test
checks that an official pair gives exactly the official score). Every stage of 4.1 is scored on both sets
(`scripts/heldout_study.py`, 720 simulations, 2 min); consecutive stages are compared scenario by scenario.

| step | change, official 30 | 60 new, uniform lengths (± 1 paired SE; better / worse) | 60 new, official lengths |
|---|---|---|---|
| all-ones → k-means forms | −0.457 | −0.155 ± 0.065 (28 / 31) | −0.130 ± 0.049 (37 / 22) |
| → surrogate-ES forms | −0.021 | −0.009 ± 0.016 (23 / 21) | −0.006 ± 0.012 (29 / 24) |
| → GA on the fast simulator (+ θ) | −0.040 | **−0.046 ± 0.017** (39 / 19) | **−0.033 ± 0.012** (37 / 21) |
| → official tuning, 6 parameters | −0.027 | −0.014 ± 0.007 (18 / 13) | −0.010 ± 0.005 (26 / 20) |
| → official ES, 44 parameters | −0.0011 | −0.0001 ± 0.0005 (1 / 2) | −0.0015 ± 0.0017 (5 / 5) |
| → terminal guidance (Decision 19) | −0.0139 | **0.0000** (0 / 0) | −0.0002 ± 0.0002 (2 / 0) |
| → second official ES (Decision 22) | −0.0016 | −0.0000 ± 0.0005 (3 / 2) | +0.0002 ± 0.0012 (4 / 5) |

An exact sign test (`stats.sign_test_p`, paired, ties left out) asks whether a step makes *more* new scenarios
better than worse: only the GA step does (p = 0.012 and 0.048 on the two sets); the k-means forms and the
official tuning gain on average through large improvements on a minority of scenarios (p = 0.79 / 0.07 and
0.47 / 0.46), and no other step comes near significance.

The first set draws the distance uniformly in 250–3 500 px and redraws the whole scenario until it fits on the
map; long routes fit less often, so its routes are short (mean T_min 91 steps against 150 officially). The
second set (`heldout_study.py 10 2026 official`) takes each distance from the official ones (± 10 %) and
redraws only the start and the direction (mean T_min 155): the conclusions are the same.

![held-out scenarios](docs/img/heldout.png)

![held-out method](docs/img/diag_heldout.png)

* The steps built on structure carry over: the GA on the fast simulator (morph threshold θ, forms for the
  whole terrain) gains as much on new scenarios as on the official ones, the official 6-parameter tuning about
  half of its gain.
* The k-means forms help on new scenarios too, but much less (−0.15 instead of −0.46) and not everywhere
  (28 better, 31 worse): the official scenarios cross terrain where the all-ones form is particularly slow.
* The official ES steps are fitted to the 30 official scenarios: both the long ES of Decision 10 and the
  second one of Decision 22 are invisible on new scenarios; the terminal guidance changes *nothing* there: none of the 60 new samples lies at the
  border, and its one-step gains on three other official maps do not repeat. It is a targeted fix for one
  quirk of the official scenario set, which is exactly what the competition scores, and it costs nothing
  elsewhere.
* The absolute levels differ (1.86 / 1.90 vs 2.12): the official scenarios are harder than random ones, and
  not only because they are longer. With the same route lengths, 55 of 60 new samples are reached and the
  reached runs are faster on five of the six maps (T/T_min 1.88 vs 2.11 on average; map 4: 1.68 vs 2.16,
  map 3: 2.02 vs 2.38; only map 2 is similar): the official routes cross slow terrain more often. So only
  the *changes* are comparable.

#### 4.7 Should the morph threshold change near the end of the route? (Decision 21)
`controller.add_endgame_threshold(x, r, δ)` lowers the threshold to θ − δ once d/d0 < r (a second free neuron,
same "near" signal as 3.14). `scripts/endgame_morph.py [--more]` tried 36 points (r up to 0.5, δ from −0.65 =
"always morph" to +0.4 = "never morph"), each on the 30 official and the 60 held-out scenarios. Fewer changes
near the end (δ > 0) are clearly worse (up to +0.18 official, +0.11 held-out), more changes (δ < 0) too once
r ≥ 0.3 or |δ| ≥ 0.2; the best point (r = 0.1, δ = −0.1) is within one standard error on both sets
(−0.0008 ± 0.0009 and −0.0014 ± 0.0013). **Rejected:** one constant θ along the whole route is already close
to the best rule of this kind; the remaining morph-timing gap (DP bound, 4.3) depends on *which* terrain lies
ahead, not on how much road is left.

### 5. Conclusions
1. **Structure beats blind search.** Random search in 19 133 dimensions stays at f ≈ 9.4; writing a
   proportional steering controller into the network by hand gives 2.69 with zero search.
2. **The forms are a clustering problem.** Clustering terrain patches with the official velocity function as
   similarity (our velocity k-means) is a fast and effective way to design the 4 forms (2.69 → 2.21).
3. **Cheap surrogates make search affordable, but only up to a point.** The 1-D fast simulator (75× faster)
   allowed thousands of evaluations for masks and morph threshold; the final, fine decisions had to be made with
   the official simulator because the simulation is chaotic (≈ 0.06 error per scenario).
4. **Exact algorithms as measuring sticks.** Dijkstra (steering) and dynamic programming (morph timing) do not
   produce a controller, but they tell us where the remaining time is lost: the morph cooldown
   (optimal timing 1.835 vs 2.153) and driving through slow terrain (oracle 1.89 vs 2.14).
5. **Negative results.** Imitation learning of the oracle (DAgger) and a random-feature morph policy did not
   beat the hand-designed controller; tuning on a subset of scenarios over-fits.
6. **Why the surrogates stop helping — measured.** The objective is piecewise constant on a very fine scale:
   a 0.01 % change of every gene already moves the fitness by 0.002–0.003, and around the tuned solution all
   18 random perturbations were worse (Decision 13). No local model can predict such a function, which is why
   searches on rollout tracks and even a trust-region method were rejected by the official simulator.
7. **What would still pay off, and why the network cannot do it.** Morphing only when the new form is also
   better over the next ~32 px would gain ~10 %; the information is inside the network's view, but the speed
   of the asymmetric forms depends on the heading while the view is not rotated, so even oracle features of
   the view cannot predict it linearly (Decision 14).
8. **Comparisons need several seeds.** Over 10 seeds the (1+1)-ES beats the GA and random search in every run
   (exact Mann-Whitney p = 1.1·10⁻⁵, the smallest possible with 10 + 10 runs), and step-size restarts make it
   significantly *worse* (p = 0.029): a single run would not have shown either (Decision 15).
9. **Know what the score is made of.** Switching off one component at a time shows that the forms (+0.55)
   and morphing at all (+0.38) carry the result, the morph *timing* adds 0.08, and one searched component (the
   random-feature read-out) contributes nothing. The tuned point (2.139) is a pit < 1 % wide in every tuned
   parameter, 4.4 σ below random nearby points: found by the search, exact for these 30 scenarios, but not a
   robust optimum (Decision 17).
10. **Held-out scenarios separate skill from fitting.** On 60 new scenarios of the same maps the
   structural steps carry over (GA + θ: −0.046 ± 0.017, as much as officially), the official tuning about half,
   and the last steps (both official ES runs, terminal guidance) not at all: they are fitted to the 30 official
   scenarios, which is what the competition scores, but they are not better rovers (Decision 20).

Best solution: official fitness **2.1237**. **27 of 30 samples** are reached within the 500 steps; in the other 3
(map 2/scenario 1, map 3/3, map 6/5) the route is too long for 500 steps. The map 5/5 sample lies 1.6 px
*outside* the area the official code allows; a straight approach crosses the border first, and the terminal
guidance of Decision 19 (aim 14° beside the sample in the last 1.8 % of the route) collects it (details in
docs/DECISIONS.md, "why samples are missed"). Submission: [submission/morphing-rovers.json](submission/morphing-rovers.json).

**Future work:** a morph decision that looks ahead along the path (the DP shows up to 15 % gain, a 32 px
look-ahead 10 %, Decision 14) — it needs convolutions that undo the heading rotation and evaluate each form's
speed on the terrain ahead; and steering learned from a local oracle that only uses what the 89×89 view
contains.

### 6. Limitations and threats to validity
What the numbers above do **not** show, and why:
1. **The bounds are bounds of a model, not of the competition.** The Dijkstra and DP values in 4.3 are exact
   *within* their model (fixed forms, path on the terrain grid, velocity of the patch under the rover, the
   official cooldown). They say where our controller loses time; they do not prove that no other controller,
   or other forms, could score below 1.835 on the official simulator.
2. **The fast simulator is an approximation.** It follows a fixed track (the straight line, or a recorded
   rollout) while the real rover steers, so a change that helps on the tracks can hurt on the real path
   (≈ 0.06 error per scenario). This is why every final decision was made on the official simulator, and why
   rankings measured only on the fast simulator (4.2, Decision 15) are rankings *of the search methods on that
   surrogate*, from one start point and one budget (2 000 evaluations).
3. **No train/test split for the submission.** The competition scores the same 30 fixed scenarios that we
   tuned on, so 2.124 is the value of the official objective, not an estimate of performance on unseen
   scenarios. The held-out study (4.6) measures this directly on new scenarios of the *same six maps*: the
   last tuning steps do not carry over. New maps (other terrain) were not available and are not covered.
   Where we did tune on a subset, the other scenarios got worse (conclusion 5), and the tuned point (2.139) is a
   narrow pit: a 2 % change of the steering gain costs 0.03 (sensitivity lines in 4.1, Decision 17).
4. **Small samples in the analysis.** The roughness statement (Decision 13) rests on 18 random directions per
   point, the seed comparison on 10 runs per method, the luck-or-search estimate on 300 random points; the exact tests make the p-values valid for those
   samples, but the effect sizes come with the uncertainty of small samples.
5. **Timings are from one machine.** All running times (4.4) were measured on one Windows laptop with Python
   overhead included; the *slopes* (growth with the input size) are what we compare with the theory, and they
   are fitted only where the overhead no longer dominates (e.g. n ≥ 12 for the Mann-Whitney DP).
6. **Hand design.** The steering controller and the network wiring are written by hand; the search only tunes
   forms, threshold and a few gains. The result therefore depends on design choices that were checked one at a
   time (docs/DECISIONS.md), not on a search over all controllers.

## Tools used
- Project scaffold, data download, metrics and report helpers: VSI (`vsi/`).
- Official evaluation code and data: ESA Advanced Concepts Team (SpOC 2).
- Libraries: numpy (numerics), PyTorch (the official network; autograd only for the imitation experiment),
  matplotlib (figures), Pillow (GIF frames and the terrain pictures of the replay page; installed together
  with matplotlib), pytest (tests). The replay page is plain HTML + JavaScript without libraries. All
  search / optimisation / graph algorithms are our own code.

## Repository layout
| path | content |
|---|---|
| `src/layout.py` | named blocks of the 19 133-gene chromosome |
| `src/controller.py` | hand-designed steering + morph-threshold network |
| `src/evaluate.py` | parallel official evaluation on any set of scenarios |
| `src/masks.py` | velocity k-means and surrogate ES for the forms |
| `src/fastsim.py` | fast 1-D simulator, rollout tracks, DP for the morph timing |
| `src/optimizers.py` | random search, (1+1)-ES, genetic algorithm |
| `src/pathplan.py` | Dijkstra lower bound for steering |
| `src/imitation.py` | DAgger imitation of the Dijkstra oracle (experiment) |
| `src/morphpolicy.py` | random-feature morph policy (experiment) |
| `src/stats.py` | exact Mann-Whitney rank test (DP for the U distribution) for comparing optimisers |
| `src/trustregion.py` | trust-region model management: surrogate search verified officially |
| `src/heldout.py` | new random scenarios on the official maps, run with the unchanged official simulator |
| `src/trajectories.py` | records the official rover paths (position, form, speed per step) for the pictures |
| `src/algorithms.py` | the algorithms run by `python tasks.py run` |
| `scripts/` | experiments behind every number in this report and in docs/DECISIONS.md |
| `tests/` | 220 tests (layout vs official network, velocity vs official, Dijkstra and DP vs brute force, doc links, …) |
| `submission/morphing-rovers.json` | submitted decision vector (official fitness 2.123711) |
| `docs/MBROJTJA.md` | defence preparation (in Albanian) |

## Reproducing the results
Every number in the report comes from one script in `scripts/` (run from the repository root with the
`.venv` Python; outputs go to `results/`, which is not committed). In the order of the design log:

| decision | script | reads → writes |
|---|---|---|
| 1 hand-designed controller | `baseline_check.py` | — (prints official example vs controller) |
| 3 velocity k-means | `mask_experiment.py`, then `mask_refine.py`; `diagnose.py` (where time is lost) | → `kmeans_forms.npy` → `refined_forms.npy` |
| 4 fast simulator | `fastsim_check.py` (fidelity, speed); `optimise_masks_fastsim.py es\|ga\|rs <evals> <seed>` | `tracks.pkl` → `fast_<method>_<seed>.npy` |
| 5 multi-fidelity | `tune_official.py results/fast_ga_1.npy <seconds>` | → `best_tuned.npy` (2.1403) |
| 6 Dijkstra bound / oracle | `dijkstra_bound.py`, `plan_all.py`, `oracle_follow.py` | `best_tuned.npy` → `dijkstra_bound.json`, `plans.json` |
| 7 DP morph timing | `dp_bound.py` (bound); `tests/test_fastsim.py` (DP vs brute force) | `tracks.pkl` → printed |
| 8 DAgger | `imitation_fit.py`, `dagger.py <rounds> <epochs>` | `plans.json` → `best_dagger.npy` |
| 9 random-feature policy | `morph_policy.py`, `rollout_tracks_check.py` | → `morph_policy_*.npy`, `rollout_tracks_q.pkl` |
| 10 official ES | `official_es.py results/best_tuned.npy <seconds> results/best_official_es.npy` | → `best_official_es.npy` (2.1393) |
| 11 subset vs all | `subset_validation.py <seconds>` | `fast_ga_1.npy` → `subset_tuned.npy` |
| 12 rollout-track search | `rollout_track_search.py <evals> <every> <seed>` | `rollout_tracks_q.pkl` → `rollout_search_best.npy` |
| 13 trust region, roughness | `trust_region_official.py`, `roughness.py results/best_tuned.npy` | → `trust_region_best.npy`, `docs/img/roughness.png` |
| 14, 16 look-ahead morphing, radial forms | `lookahead_study.py`, `lookahead_information.py`, `radial_forms.py` | `tracks.pkl` → `docs/img/lookahead.png` |
| missed samples | `screen_scenario.py results/best_official_es.npy <N> <eps> <out>` | two-stage screening on map 5/5 |
| 17 ablation, sensitivity | `ablation.py`, `sensitivity.py [--fine \| --scales]`, `pit_grid.py`, `selection_effect.py` | `best_official_es.npy`, `refined_forms.npy` → `ablation*.csv`, `docs/img/ablation*.png`, `sensitivity*.png`, `pit_grid.png`, `selection_effect.png` |
| 19 terminal guidance | `terminal_guidance.py [--fine]` | `best_official_es.npy` (2.1393) → `terminal_guidance*.csv`, `terminal_guidance_best.npy` (2.1253); `--plot` → `docs/img/terminal_guidance.png` |
| 20 held-out scenarios | `heldout_study.py [per_map] [seed] [uniform\|official]` (`--plot` redraws) | stages of 4.1 → `heldout[_official].csv`, `docs/img/heldout.png` |
| 21 end-game threshold | `endgame_morph.py [--more]` | submission + held-out scenarios → `endgame_morph*.csv` |
| 22 second official ES | `official_es.py results/terminal_guidance_best.npy 3600 results/best_official_es_tg.npy 11 0.5` | → `best_official_es_tg.npy` (2.1237); third run `official_es.py results/best_official_es_tg.npy 7200 results/best_official_es_tg2.npy 13 0.3`: no gain |
| 4.2 seeds comparison | `compare_seeds.py 2000 10` | `tracks.pkl`, `refined_forms.npy` → `docs/img/compare_seeds.png` |
| report | `figures.py`, `diagrams.py`, `scaling.py`, `per_scenario.py` | → `docs/img/` |
| rover paths | `rover_paths.py [--plot]`, `rover_animation.py [map scenario]`, `rover_viewer.py`, `stage_paths.py [--plot]`, `race_animation.py [map scenario]`, `maps_overview.py`, `form_speeds.py` | submission → `rover_paths.pkl`, `docs/img/rover_paths.png`, `rover_animation_*.gif`, `docs/viewer/rover_viewer.html`, `docs/img/maps.png`; 4 stages → `stage_paths.pkl`, `docs/img/stage_paths.png`, `race_map3_sc2.gif` |
| submission | `make_submission.py <candidate .npy> ...`; `check_submission.py` (re-scores the file) | → `submission/morphing-rovers.json` (checked with `udp.fitness`) |

`scripts/_paths.py` is the shared set-up imported by every script (import path and working directory).

# Morphing Rovers

Algorithm Design & Analysis project, based on the ESA SpOC 2 challenge
[Morphing Rovers](https://optimise.esa.int/challenge/spoc-2-morphing-rovers/About).
Problem statement: [docs/PROBLEM.md](docs/PROBLEM.md).

<!-- vsi:status:start -->
<!-- vsi:status:end -->

## Quick start
```bash
python tasks.py start     # data, tests, first run, charts, report, progress
python tasks.py test      # unit tests
python tasks.py run       # all algorithms -> results/metrics.csv + submission JSON
python tasks.py plots     # charts
python tasks.py check     # progress against docs/REQUIREMENTS.md
```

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

#### 3.1 Random search (baseline) — `algorithms.random_search`
```
best ← none
while time left:
    x ← uniform sample in the official bounds (integers rounded)
    if f_subset(x) < f_subset(best): best ← x
return best
```
Time $O(E \cdot S \cdot T \cdot c)$, space $O(n)$.

#### 3.2 Hand-designed steering controller — `controller.steering_chromosome`
```
x ← zeros; all activations ← Hard-Tanh (identity on [-1, 1])
W_h1[0, angle_input] ← 1; W_h1_h2[0, 0] ← 1; W_h2_h3[0, 0] ← 1; W_out[1, 0] ← gain (= 4)
greedy:    b_out[0] ← +1                                   (always ask to morph)
threshold: wire efficiency the same way; W_out[0, 1] ← -10; b_out[0] ← 10·θ   (morph only if v_prev < θ)
```
Result: $\omega = \mathrm{clip}(\text{angle error}, \pm\pi/4)$, a proportional controller.
Time $O(n)$ to build, no search.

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
~120 ms instead of ~9 s.

#### 3.5 (1+1) Evolution Strategy with the 1/5 rule — `optimizers.one_plus_one_es`
```
x ← x0; σ ← σ0
while budget left:
    y ← clip(x + σ·N(0, I))
    if f(y) ≤ f(x): x ← y; σ ← σ · 1.5^(1/4)
    else:           σ ← σ · 1.5^(−1/16)
```
Time $O(E \cdot (n + \text{cost}(f)))$, space $O(n)$.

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

#### 3.7 Multi-fidelity tuning — `algorithms.tune_official`
Coarse search (3.5/3.6) on the fast simulator, then a (1+1)-ES on 6 numbers
$[\theta, \text{gain}, s_0..s_3]$ ($s_i$ scales mask $i$) with the exact official objective.
Time $O(E \cdot S \cdot T \cdot c)$ with small $E$ (tens), space $O(n)$.

### 4. Experiments and results
All numbers are the official fitness (mean over the 30 scenarios, lower is better, 1.0 = ideal), measured on
a laptop with 8 logical cores. Design log with all details: [docs/DECISIONS.md](docs/DECISIONS.md).

#### 4.1 Progress of the solution
| step | what changed | official fitness |
|---|---|---|
| official example chromosome | — | 7.985 |
| random search (60 s) | uniform samples in the bounds | 9.356 |
| hand-designed controller | steer straight to the sample, all-ones masks | 2.686 |
| velocity k-means masks | 4 forms = clusters of terrain patches | 2.228 |
| + (1+1)-ES on the surrogate | travel-time surrogate optimised directly | 2.207 |
| + morph threshold, GA on the fast simulator | morph only when slow (θ ≈ 0.35) | 2.167 |
| + official fine tuning (6 parameters) | multi-fidelity (1+1)-ES, 299 evaluations | 2.140 |
| + long official ES (44 parameters) | incl. random-feature morph read-out, ~290 evaluations | **2.139** |

Training on a subset of 6 scenarios over-fits (subset 2.248 → 2.213, the other 24 get worse 2.147 → 2.162;
Decision 11), so the final tuning always uses all 30 scenarios.

#### 4.2 Algorithm comparison on the fast simulator (masks + θ, 3 000 evaluations, same start)
| method | fast cost | official fitness |
|---|---|---|
| random search | 2.138 (no improvement) | 2.177 |
| (1+1)-ES | **2.108** | 2.177 |
| genetic algorithm | 2.133 | **2.167** |

#### 4.3 Bounds: how far could we still go?
| model (all 30 scenarios) | value |
|---|---|
| straight path, best form always available (no cooldown) | 1.50 |
| Dijkstra path, no cooldown | 1.28 |
| official rover following the Dijkstra path (oracle) | 1.887 |
| straight path, optimal morph timing (DP) | 1.853 |
| straight path, our threshold policy | 2.153 |

The two big remaining sources of loss are the morph cooldown and steering through slow terrain; both need
decisions based on the terrain *ahead*. Our attempts to learn them (imitation learning, Decision 8;
random-feature morph policy, Decision 9) have not beaten the hand-designed controller yet.

#### 4.4 Theory vs measured running time
`scripts/scaling.py` times our building blocks for growing inputs and fits the slope of log(time) vs
log(size) (slope 1 = linear). Figure: [docs/figures/scaling.png](docs/figures/scaling.png).

| block | claimed complexity | measured slope | comment |
|---|---|---|---|
| `masks.velocity_matrix` (N patches) | O(k·N·121) | 1.23 | linear; small N are dominated by numpy overhead / cache |
| `fastsim.run_track` (L pixels) | O(min(L/v̄, T)) | 0.96 | linear until the 500-step cap, constant after it (grey crosses) |
| `fastsim.optimal_schedule_steps` (L pixels) | O(L·k·9) | 0.92 | linear, as the DP table has L·k·9 cells |
| `pathplan.dijkstra` (V nodes, 8V edges) | O((V+E) log V) | 1.02 | the log factor is too small to see in this range |
| official evaluation (S scenarios, 1 process) | O(S·T·c) | 1.00 | ~1.2 s per scenario; 8 processes: 30 scenarios in ~9 s |

#### 4.5 Automatic results table (`python tasks.py run`)
<!-- vsi:results:start -->
<!-- vsi:results:end -->

### 5. Conclusions
_To be written._

## Tools used
- Project scaffold, data download, metrics and report helpers: VSI (`vsi/`).
- Official evaluation code and data: ESA Advanced Concepts Team (SpOC 2).

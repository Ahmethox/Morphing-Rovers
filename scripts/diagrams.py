"""Diagrams of our own algorithms -> docs/img/diag_*.png and docs/img/diagrams.md (Mermaid)."""
from pathlib import Path
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
from vsi.diagrams import Diagram, Node

DIAGRAMS = {
    "pipeline": Diagram("Our solution pipeline", [
        Node("s", "6 maps + 30 scenarios", "data"),
        Node("c", "Hand-designed controller:\nwires steer to the sample"),
        Node("k", "Velocity k-means:\n4 forms from terrain patches"),
        Node("f", "Fast 1-D simulator:\nES / GA on forms + theta"),
        Node("o", "Official simulator:\n(1+1)-ES on few parameters"),
        Node("b", "Bounds: Dijkstra (steering)\nDP (morph timing)"),
        Node("r", "Submission JSON\n(udp.fitness checked)", "round")],
        [("s", "c", ""), ("c", "k", ""), ("k", "f", ""), ("f", "o", ""), ("o", "r", ""), ("o", "b", "where is time lost?")]),
    "velocity_kmeans": Diagram("Velocity k-means for the rover forms", [
        Node("s", "Terrain patches along\nthe 30 straight paths", "data"),
        Node("i", "k-means++ seeding:\n4 spread-out patches"),
        Node("a", "Assign each patch to the\nform with highest V(F, P)"),
        Node("q", "Labels changed?", "diamond"),
        Node("u", "Form = mean of its patches;\nkeep best-so-far forms"),
        Node("r", "Best of 10 restarts,\nthen (1+1)-ES refinement", "round")],
        [("s", "i", ""), ("i", "a", ""), ("a", "q", ""), ("q", "u", "yes"), ("u", "a", ""), ("q", "r", "no")]),
    "multi_fidelity": Diagram("Multi-fidelity search", [
        Node("s", "Start: k-means forms,\ntheta = 0.35", "round"),
        Node("t", "Build tracks once\n(terrain every pixel)", "data"),
        Node("m", "Mutate forms + theta"),
        Node("e", "Fast 1-D simulator\n(~120 ms)"),
        Node("q", "Budget left?", "diamond"),
        Node("o", "(1+1)-ES on theta, gain,\nmask scales: official sim"),
        Node("r", "Best chromosome", "round")],
        [("s", "t", ""), ("t", "m", ""), ("m", "e", ""), ("e", "q", ""), ("q", "m", "yes"), ("q", "o", "no"), ("o", "r", "")]),
    "dp_morph": Diagram("Dynamic programme: optimal morph timing", [
        Node("s", "Speeds v[form, pixel]\nof one track", "data"),
        Node("b", "steps = 0 within\n6 px of the sample"),
        Node("p", "Next pixel p, going\nfrom the end backwards"),
        Node("c", "Cooldown > 0?", "diamond"),
        Node("k", "Keep form:\n1 + steps[p', form, c-1]"),
        Node("d", "min(keep, morph to best):\n1 + steps[p', ., .]"),
        Node("q", "p = 0 reached?", "diamond"),
        Node("r", "steps[0, form 0, 0]", "round")],
        [("s", "b", ""), ("b", "p", ""), ("p", "c", ""), ("c", "k", "yes"), ("c", "d", "no"),
         ("k", "q", ""), ("d", "q", ""), ("q", "p", "no"), ("q", "r", "yes")]),
    "trust_region": Diagram("Trust-region model management", [
        Node("s", "Current chromosome x,\nradius r", "round"),
        Node("t", "Rollout tracks around x\n(30 official runs, parallel)", "data"),
        Node("m", "(1+1)-ES on the fast simulator\ninside the box |u| <= r"),
        Node("o", "Official fitness of\nthe proposal y (30 scenarios)"),
        Node("q", "f(y) < f(x)?", "diamond"),
        Node("a", "x = y; r = 2r if the\nmodel was reliable"),
        Node("h", "r = r / 2"),
        Node("e", "r < r_min or\ntime up?", "diamond"),
        Node("r", "Best verified x", "round")],
        [("s", "t", ""), ("t", "m", ""), ("m", "o", ""), ("o", "q", ""), ("q", "a", "yes"), ("q", "h", "no"),
         ("a", "e", ""), ("h", "e", ""), ("e", "t", "no"), ("e", "r", "yes")]),
    "mann_whitney_dp": Diagram("Exact Mann-Whitney p-value by dynamic programming", [
        Node("s", "Final costs of two methods\na (n runs), b (m runs)", "data"),
        Node("u", "U = pairs (a_i, b_j)\nwith a_i < b_j"),
        Node("t", "Ties in the\npooled values?", "diamond"),
        Node("e", "Enumerate all C(n+m, n)\nsplits (brute force)"),
        Node("d", "f(n,m)[u] = f(n-1,m)[u]\n+ f(n,m-1)[u-n] (memoised)"),
        Node("p", "p = share of splits with\n|U - nm/2| >= observed", "round")],
        [("s", "u", ""), ("u", "t", ""), ("t", "e", "yes"), ("t", "d", "no"), ("e", "p", ""), ("d", "p", "")]),
    "fastsim": Diagram("Fast 1-D simulator (one track)", [
        Node("s", "Track: terrain patch at\nevery pixel (built once)", "data"),
        Node("v", "Speed of the current form\nat round(pos)"),
        Node("q", "Cooldown 0 and\nlast speed < theta?", "diamond"),
        Node("m", "Morph to the best form\nhere; cooldown = 9"),
        Node("p", "pos = pos + 11 v;\ncooldown - 1"),
        Node("g", "Within 6 px of\nthe sample?", "diamond"),
        Node("r", "Score: steps / T_min\n(or penalty after 500)", "round")],
        [("s", "v", ""), ("v", "q", ""), ("q", "m", "yes"), ("q", "p", "no"), ("m", "p", ""),
         ("p", "g", ""), ("g", "v", "no"), ("g", "r", "yes")]),
    "es_one_fifth": Diagram("(1+1)-ES with the 1/5 success rule", [
        Node("s", "Parent x, step sigma", "round"),
        Node("y", "Child y = clip(x + sigma N(0, I))"),
        Node("e", "Evaluate f(y)"),
        Node("q", "f(y) <= f(x)?", "diamond"),
        Node("a", "x = y;\nsigma = sigma * 1.5^(1/4)"),
        Node("h", "sigma = sigma * 1.5^(-1/16)"),
        Node("b", "Budget left?", "diamond"),
        Node("r", "Best x and history", "round")],
        [("s", "y", ""), ("y", "e", ""), ("e", "q", ""), ("q", "a", "yes"), ("q", "h", "no"),
         ("a", "b", ""), ("h", "b", ""), ("b", "y", "yes"), ("b", "r", "no")]),
    "dijkstra_bound": Diagram("Dijkstra lower bound for steering", [
        Node("s", "Grid nodes every 8 px\nin a corridor around the line", "data"),
        Node("w", "Edge cost = length /\n(11 x best form speed)"),
        Node("h", "Heap: start with\ndistance 0"),
        Node("p", "Pop the node u with\nthe smallest distance"),
        Node("g", "u = goal?", "diamond"),
        Node("x", "Relax the 8 neighbours\nof u, push improvements"),
        Node("r", "Shortest time =\nlower bound for steering", "round")],
        [("s", "w", ""), ("w", "h", ""), ("h", "p", ""), ("p", "g", ""), ("g", "x", "no"), ("x", "p", ""),
         ("g", "r", "yes")]),
    "genetic": Diagram("Genetic algorithm (elitism, tournament, uniform crossover)", [
        Node("s", "Population: x0 +\n15 mutated copies", "round"),
        Node("e", "Evaluate every\nnew individual"),
        Node("k", "Keep the 2 best\n(elitism)"),
        Node("t", "Two parents by\ntournament of 3"),
        Node("c", "Uniform crossover;\nmutate 10 % of genes"),
        Node("f", "16 individuals?", "diamond"),
        Node("b", "Budget left?", "diamond"),
        Node("r", "Best individual", "round")],
        [("s", "e", ""), ("e", "k", ""), ("k", "t", ""), ("t", "c", ""), ("c", "f", ""), ("f", "t", "no"),
         ("f", "b", "yes"), ("b", "e", "yes"), ("b", "r", "no")]),
    "dagger": Diagram("DAgger: imitation of the Dijkstra oracle", [
        Node("s", "Dataset D: states along\noracle-steered runs", "data"),
        Node("t", "Train the free weights on D\n(Adam, wires frozen)"),
        Node("n", "Run the network in the\nofficial simulator"),
        Node("l", "Label visited states with\nthe oracle turn; D = D + new"),
        Node("q", "Rounds left?", "diamond"),
        Node("r", "Round with the best\nofficial fitness", "round")],
        [("s", "t", ""), ("t", "n", ""), ("n", "l", ""), ("l", "q", ""), ("q", "t", "yes"), ("q", "r", "no")]),
    "random_search": Diagram("Random search (baseline)", [
        Node("s", "best = none", "round"),
        Node("x", "x = uniform sample in the\nofficial bounds (integers rounded)"),
        Node("e", "f(x) on the scenarios"),
        Node("q", "f(x) < f(best)?", "diamond"),
        Node("u", "best = x"),
        Node("t", "Time left?", "diamond"),
        Node("r", "best", "round")],
        [("s", "x", ""), ("x", "e", ""), ("e", "q", ""), ("q", "u", "yes"), ("q", "t", "no"), ("u", "t", ""),
         ("t", "x", "yes"), ("t", "r", "no")]),
    "controller": Diagram("Hand-designed controller: wires through the network", [
        Node("a", "Input: angle error\nto the sample", "data"),
        Node("v", "Input: efficiency of the\nlast step (v_prev)", "data"),
        Node("w", "Wire 0 through h1, h2, h3\n(Hard-Tanh: identity)"),
        Node("e", "Wire 1 through h1, h2, h3"),
        Node("o", "out[1] = gain x angle:\nturn towards the sample", "round"),
        Node("m", "out[0] = 10 (theta - v_prev)\nmorph iff v_prev < theta", "round")],
        [("a", "w", ""), ("w", "o", ""), ("v", "e", ""), ("e", "m", "")]),
    "random_features": Diagram("Random-feature morph policy", [
        Node("s", "Random fixed conv and hidden\nweights (terrain-only features)", "data"),
        Node("p", "Precompute phi(view) at\nevery pixel of every track"),
        Node("m", "Morph iff w.phi - c v_prev + b > 0"),
        Node("e", "(1+1)-ES on (w, c, b) with\nthe fast simulator"),
        Node("o", "Validate officially\n(30 scenarios)"),
        Node("r", "Rejected: 2.174-2.178\nvs 2.140 (Decision 9)", "round")],
        [("s", "p", ""), ("p", "m", ""), ("m", "e", ""), ("e", "m", "mutate"), ("e", "o", "budget used"),
         ("o", "r", "")]),
}

if __name__ == "__main__":
    out = Path("docs/img"); out.mkdir(parents=True, exist_ok=True)
    md = ["# Diagrams of our algorithms (generated by scripts/diagrams.py)\n"]
    for name, d in DIAGRAMS.items():
        d.png(out / f"diag_{name}.png")
        md += [f"## {name}\n", "```mermaid", d.mermaid(), "```\n", f"![{name}](diag_{name}.png)\n"]
    (out / "diagrams.md").write_text("\n".join(md), encoding="utf-8")
    print("written:", sorted(p.name for p in out.glob("diag_*.png")))

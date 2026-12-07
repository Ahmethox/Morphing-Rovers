# Requirements checklist

Tick a box (`[x]`) only when it is done **and** verified. `python tasks.py check` reads this file.

## Problem & data
- [x] Problem statement copied from the official page (docs/PROBLEM.md)
- [x] Official data + evaluation code downloaded and wired (`python tasks.py data`) <!-- auto:data -->
- [x] Official packages installed (torch, torchvision, imageio) and udp.example() evaluates
- [x] udp.example() evaluates and the result is reproduced by our run script
- [x] Official example / sample solution evaluates to the expected value (test)

## Algorithms
- [x] Baseline (random search) runs end to end with the official fitness <!-- auto:baseline -->
- [x] Hand-designed baseline (sensible masks + controller that steers straight to the target)
- [x] Evolutionary method (GA / ES / CMA-ES) on masks and network parameters
- [x] Training on a subset of scenarios + validation on all 30
- [x] At least one idea designed or modified by us (documented in DECISIONS.md)

## Analysis
- [x] Pseudocode for every algorithm (README)
- [x] Time & space complexity for every algorithm (README)
- [x] Why the problem is hard / why heuristics are used

## Experiments
- [x] Metrics recorded: fitness, runtime, peak memory, fitness evaluations <!-- auto:metrics -->
- [x] Results on every problem instance
- [x] Algorithm comparison table
- [x] Convergence plot (best fitness over time) per problem
- [x] Theory vs measured performance (scaling discussion)

## Delivery
- [x] Submission JSON per problem, checked with the official fitness function
- [x] README report complete (all sections filled)
- [x] Defense preparation: can explain every algorithm and design decision (docs/MBROJTJA.md: demo, algorithms, 25 questions)

"""Optimisers for the ESA Morphing Rovers challenge.

Every optimiser has the signature  algo(udp, budget_seconds, meter, rng) -> list[chromosome]
and is registered in ALGORITHMS so that `python tasks.py run` runs it on the official problem.
"""

from __future__ import annotations

ALGORITHMS: dict = {}

"""How much could smarter steering gain? A Dijkstra lower bound on a grid around the straight path.

The rover's speed depends on the terrain under it *and on its heading* (the terrain patch is rotated to the
heading). If it could drive around slow terrain, a curved path might be faster than the straight one.
We estimate the best possible gain:

  * a grid of points every `stride` pixels in a corridor around the segment landing -> sample;
  * from every point the rover may move to any of the 8 neighbours; the move with heading h costs
        length / (11 * v(point, h)),   v = max_i V(F_i, terrain at point rotated to h)
    i.e. the time it needs if it always had the best form ("free morphing", no cooldown);
  * Dijkstra's algorithm gives the fastest grid path; we compare it with the straight path in the same model.

Dijkstra (own implementation with a binary heap):
    dist[start] = 0; push (0, start)
    while heap: pop (d, u); if u is done: continue; mark u done
        for every neighbour w of u: if d + cost(u, w) < dist[w]: dist[w] = ...; push
Time O((V + E) log V) with V grid points and E = 8V moves; space O(V).
"""

from __future__ import annotations

import heapq

import numpy as np
import torch

from masks import velocity_matrix

MOVES = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]   # 8 headings, 45° apart


def dijkstra(n_nodes: int, neighbours, start: int, goal: int) -> tuple[float, list[int]]:
    """Shortest path on a graph given by neighbours(u) -> [(w, cost >= 0)]. Returns (distance, path)."""
    dist = [float("inf")] * n_nodes
    prev = [-1] * n_nodes
    done = [False] * n_nodes
    dist[start] = 0.0
    heap = [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        if u == goal:
            break
        for w, c in neighbours(u):
            if d + c < dist[w]:
                dist[w] = d + c
                prev[w] = u
                heapq.heappush(heap, (dist[w], w))
    path, u = [], goal
    while u != -1:
        path.append(u)
        u = prev[u]
    return dist[goal], path[::-1]


def corridor_bound(udp, forms, map_id, start, goal, stride=6, half_width=120):
    """(Dijkstra time, straight-line time) in steps, both with free morphing, for one scenario."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    # grid in world coordinates, axis-aligned, covering the corridor's bounding box
    lo = np.minimum(start, goal) - half_width
    hi = np.maximum(start, goal) + half_width
    h, w = udp.env.heightmap_sizes[map_id]
    margin = 60                                         # official MIN_BORDER_DISTANCE is 53
    lo = np.maximum(lo, margin)
    hi = np.minimum(hi, [w - margin, h - margin])
    xs = np.arange(lo[0], hi[0] + 1e-9, stride)
    ys = np.arange(lo[1], hi[1] + 1e-9, stride)
    seg = goal - start
    seg_len = np.linalg.norm(seg)

    def in_corridor(p):
        t = np.clip(np.dot(p - start, seg) / seg_len ** 2, 0, 1)
        return np.linalg.norm(p - (start + t * seg)) <= half_width

    nodes = [(i, j) for i in range(len(xs)) for j in range(len(ys))
             if in_corridor(np.array([xs[i], ys[j]]))]
    index = {ij: k for k, ij in enumerate(nodes)}
    # best velocity at every node for every heading: one official view extraction each
    speed = np.zeros((len(nodes), 8))
    for k, (i, j) in enumerate(nodes):
        pos = torch.Tensor([xs[i], ys[j]])
        views = [udp.env.extract_local_view(pos, float(np.arctan2(dy, dx)), map_id)[1].numpy() for dx, dy in MOVES]
        speed[k] = velocity_matrix(forms, np.array(views)).max(axis=0)

    def nearest(p):
        return min(range(len(nodes)), key=lambda k: np.sum((np.array([xs[nodes[k][0]], ys[nodes[k][1]]]) - p) ** 2))

    def neighbours(u):
        i, j = nodes[u]
        for m, (dx, dy) in enumerate(MOVES):
            v = index.get((i + dx, j + dy))
            if v is not None:
                yield v, stride * np.hypot(dx, dy) / (11.0 * max(speed[u, m], 1e-6))

    s, g = nearest(start), nearest(goal)
    best, path = dijkstra(len(nodes), neighbours, s, g)

    # straight line in the same model: sample the segment, heading = segment direction
    heading = float(np.arctan2(seg[1], seg[0]))
    pts = [start + seg * t for t in np.arange(0, 1, stride / seg_len)]
    views = [udp.env.extract_local_view(torch.Tensor(p), heading, map_id)[1].numpy() for p in pts]
    v = velocity_matrix(forms, np.array(views)).max(axis=0)
    straight = float(np.sum(stride / (11.0 * np.maximum(v, 1e-6))))
    return float(best), straight, [(xs[nodes[k][0]], ys[nodes[k][1]]) for k in path]

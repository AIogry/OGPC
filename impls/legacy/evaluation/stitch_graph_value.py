"""Offline check of empirical shortest-path values. Run with Python 3 and NumPy."""
import argparse
import hashlib
import heapq
import json
from pathlib import Path

import numpy as np


TOL = 1e-10


def digest(array, dtype):
    array = np.ascontiguousarray(array, dtype=np.dtype(dtype))
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def solve(n, src, dst, costs, backend):
    """Rows are goals; each row gives distances TO this goal in the original graph."""
    if backend != "heap":
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import dijkstra
        except ImportError:
            if backend == "scipy":
                raise
        else:
            reverse = csr_matrix((costs, (dst, src)), shape=(n, n))
            reverse.sort_indices()
            return dijkstra(reverse, directed=True), "scipy"
    reverse = [[] for _ in range(n)]
    for i, j, cost in zip(src.tolist(), dst.tolist(), costs.tolist()):
        reverse[j].append((i, cost))
    dist = np.empty((n, n), dtype=np.float64)
    for goal in range(n):
        best = [float("inf")] * n
        best[goal] = 0.0
        heap = [(0.0, goal)]
        while heap:
            cost, node = heapq.heappop(heap)
            if cost != best[node]:
                continue
            for predecessor, weight in reverse[node]:
                proposal = cost + weight
                if proposal < best[predecessor]:
                    best[predecessor] = proposal
                    heapq.heappush(heap, (proposal, predecessor))
        dist[goal] = best
    return dist, "heap"


def one_step(values, goal, src, dst, costs):
    """Synchronous min-plus backup with an absorbing zero-cost goal."""
    updated = np.full(len(values), np.inf, dtype=np.float64)
    np.minimum.at(updated, src, costs + values[dst])
    updated[goal] = 0.0
    return updated


def read_policy(dist, src, dst, costs):
    """Given local edge costs and goal distances, recover the greedy successor."""
    n = len(dist)
    split = np.searchsorted(src, np.arange(n + 1))
    result = np.full((n, n), -1, dtype=np.int32)
    np.fill_diagonal(result, np.arange(n))
    ties = 0
    for start in range(n):
        lo, hi = split[start:start + 2]
        goals = np.flatnonzero(np.isfinite(dist[:, start]) & (np.arange(n) != start))
        if not len(goals):
            continue
        successors = dst[lo:hi]
        candidate_costs = costs[lo:hi] + dist[np.ix_(goals, successors)]
        result[goals, start] = successors[np.argmin(candidate_costs, axis=1)]
        close = np.abs(candidate_costs - dist[goals, start, None]) <= TOL
        ties += int(np.sum(close.sum(axis=1) > 1))
    return result, ties


def reconstruct_distances_only(dist):
    """Input indexed [start,goal]. Recover positive indecomposable distances."""
    recovered = {}
    for start, row in enumerate(dist):
        remaining = row.copy()
        remaining[start] = np.inf
        while True:
            k = int(np.argmin(remaining))
            if not np.isfinite(remaining[k]):
                break
            recovered[start, k] = float(row[k])
            finite = np.isfinite(row) & np.isfinite(dist[k])
            via_k = np.zeros(len(row), dtype=bool)
            via_k[finite] = np.abs(row[finite] - row[k] - dist[k, finite]) <= TOL
            remaining[via_k] = np.inf
    return recovered


def check(data_dir, backend):
    meta = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    graph = data_dir / "graph.npz"
    if hashlib.sha256(graph.read_bytes()).hexdigest() != meta["compact_graph_file_sha256"]:
        raise ValueError("Compact graph does not match manifest")
    with np.load(graph, allow_pickle=False) as item:
        n = len(item["nodes"])
        src, dst = item["edge_from"], item["edge_to"]
        costs = item["edge_cost"].astype(np.float64)
    assert np.all(np.diff(src) >= 0) and np.all(costs > 0)
    dist, backend = solve(n, src, dst, costs, backend)
    reference = meta["reference_outputs"]
    assert digest(dist, "<f8") == reference["distance_by_goal"]["data_little_endian_c_order_sha256"]
    residual, finite_count = 0.0, 0
    for goal, row in enumerate(dist):
        updated = one_step(row, goal, src, dst, costs)
        finite = np.isfinite(row)
        assert np.array_equal(finite, np.isfinite(updated))
        residual = max(residual, float(np.max(np.abs(updated[finite] - row[finite]))))
        finite_count += int(finite.sum())
    policy, ties = read_policy(dist, src, dst, costs)
    assert digest(policy, "<i4") == reference["next_by_goal"]["data_little_endian_c_order_sha256"]
    recovered = reconstruct_distances_only(dist.T.copy())
    truth = dict(zip(zip(src.tolist(), dst.tolist()), costs.tolist()))
    assert recovered == truth
    example = meta["example"]
    goal, start = example["mixed_goal_node"], example["start_node"]
    row = np.full(n, np.inf)
    row[goal] = 0
    first = None
    optimum = dist[goal, start]
    for iteration in range(1, n):
        row = one_step(row, goal, src, dst, costs)
        if np.isfinite(row[start]) and first is None:
            first = iteration
        if row[start] == optimum:
            break
    assert row[start] == optimum and np.isclose(optimum, example["mixed_graph_distance"])
    assert first == iteration == 127 and residual == 0
    degrees = np.bincount(src, minlength=n)
    return dict(backend=backend, nodes=n, edges=len(src), entries_per_distance_table=n*n,
                finite_pairs_including_diagonal=finite_count, max_finite_Bellman_residual_m=residual,
                greedy_next_hops_reproduced=finite_count-n, next_hop_ties_at_tolerance=ties,
                tolerance_m=TOL, mean_outdegree=float(degrees.mean()), maximum_outdegree=int(degrees.max()),
                edges_reconstructed_from_distances_only=len(recovered),
                distance_and_hop_table_storage_MiB=(dist.nbytes+policy.nbytes)/2**20,
                row44_start_node=start, row44_goal_node=goal, row44_distance_m=optimum,
                row44_first_finite_synchronous_backup=first, row44_first_optimal_backup=iteration,
                distance_table_matches_original=True, next_hop_table_matches_original=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory with compact graph.npz and provenance.json")
    parser.add_argument("--backend", choices=["auto", "heap", "scipy"], default="auto")
    args = parser.parse_args()
    print(json.dumps(check(args.data_dir, args.backend), indent=2))

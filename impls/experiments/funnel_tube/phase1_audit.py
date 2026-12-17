"""Geometry and strict connectivity audits for frozen Phase 1 tubes and ports."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from impls.experiments.graph_construction.seam_pruning_probe import corridor, path_result
from impls.graphs.port_graph import PortGraphQuery


def packed_ports(graph):
    return graph.frame_offsets[graph.ports[:, 0]] + graph.ports[:, 1]


def graph_counts(graph):
    fragment, local = graph.ports.T
    lengths = np.diff(graph.frame_offsets)[fragment]
    return dict(ports=len(local), mids=int(((local > 0) & (local < lengths - 1)).sum()),
                seams=int(graph.seam_mask.sum()), internal_edges=int((~graph.seam_mask).sum()))


def walls(grid, a, b):
    # Keep the historical distinction between wall penetration and exact corner touch.
    reasons = grid.pair_reasons(a, b)
    counts = dict(pairs=len(reasons), leaks=int((reasons == 'wall').sum()),
                  corner_only=int((reasons == 'corner').sum()), nonfinite=int((reasons == 'nonfinite').sum()))
    counts['leak_rate'] = counts['leaks'] / counts['pairs'] if counts['pairs'] else None
    return reasons == 'wall', counts


def cell_ids(grid, xy):
    cells = grid.cells_of(xy)
    dimensions = np.array(grid.cells.shape)
    inside = ((cells >= 0) & (cells < dimensions)).all(axis=1)
    out = np.full(len(xy), -1, np.int32)
    row, col = cells[inside].T
    out[inside] = np.where(grid.cells[row, col] == 0, row * dimensions[1] + col, -1)
    return out


def branch_events(grid, xy, spans):
    """Enumerate real turns and non-U-turn junction crossings, with raw approach/exit frames."""
    width = grid.cells.shape[1]
    degree = {r * width + c: len(grid.neighbors((r, c))) for r, c in grid.open}
    cells = cell_ids(grid, xy)
    records = []
    for lo, hi in spans:
        a, b = cells[lo:hi - 1], cells[lo + 1:hi]
        changes = np.flatnonzero((a != b) | (a < 0) | (b < 0))
        previous = None
        for local in changes:
            row = int(lo + local)
            left, right = int(cells[row]), int(cells[row + 1])
            if left < 0 or right < 0:
                previous = None
                continue
            r, c = divmod(left, width)
            rr, cc = divmod(right, width)
            if abs(r - rr) + abs(c - cc) == 1:
                visited = [left, right]
            else:
                traversed, reason = grid.traverse(xy[row], xy[row + 1])
                if reason:
                    previous = None
                    continue
                visited = list(dict.fromkeys([left, *(i * width + j for (i, j), _, _ in traversed), right]))
            for start, end in zip(visited[:-1], visited[1:]):
                if previous is not None and previous[1] == start:
                    origin, middle, incoming_row = previous
                    turn = start - origin != end - middle
                    if origin != end and (turn or degree[middle] >= 3):
                        records.append((origin, middle, end, incoming_row, row + 1))
                previous = (start, end, row)
    return np.asarray(records, dtype=np.int32).reshape(-1, 5)


def branch_retention(graph, frame_features, projections, metric, grid, xy, hq_features,
                     hq_projections, events, seam_block, executor, *, recurrent_core=None):
    """Strict, geometry-audited reachability through each event's three ordered corridor cells."""
    cells = cell_ids(grid, xy)
    step = np.flatnonzero((cells[:-1] >= 0) & (cells[1:] >= 0))
    step = step[~np.isin(step, graph.frame_offsets[1:] - 1)]
    adjacent = cells[step] != cells[step + 1]
    if adjacent.any():
        clear = grid.pair_reasons(xy[step[adjacent]], xy[step[adjacent] + 1]) == None  # noqa: E711
        step = np.r_[step[~adjacent], step[adjacent][clear]]
    seam = graph.edges[graph.seam_mask][~seam_block]
    ports = packed_ports(graph)
    seam_from, seam_to = (ports[seam[key]] for key in ('source', 'target'))
    seam_same = (cells[seam_from] >= 0) & (cells[seam_from] == cells[seam_to])
    edge_from = np.r_[step, seam_from[seam_same]]
    edge_to = np.r_[step + 1, seam_to[seam_same]]
    left, right = cells[edge_from], cells[edge_to]
    shape = grid.cells.size
    edge_code = left * shape + right
    order = np.argsort(edge_code, kind='stable')
    edge_from, edge_to, edge_code = edge_from[order], edge_to[order], edge_code[order]
    cell_frames = {c: np.flatnonzero(cells == c) for c in np.unique(cells[cells >= 0])}
    groups = defaultdict(list)
    for i, (a, b, c, *_tail) in enumerate(events):
        groups[(int(a), int(b), int(c))].append(i)
    width = 2 if recurrent_core is not None else 1
    retained = np.zeros((len(events), width), bool)
    margin = 128 * metric.width * np.finfo(np.float64).eps * max(
        1., float(np.max(np.abs(frame_features))), float(np.max(np.abs(hq_features))))

    def check(item):
        (a, b, c), event_ids = item
        if any(cell not in cell_frames for cell in (a, b, c)):
            return event_ids, np.zeros((len(event_ids), width), bool)
        frames = np.sort(np.concatenate([cell_frames[cell] for cell in (a, b, c)]))
        codes = [start * shape + end for start, end in ((a, a), (b, b), (c, c), (a, b), (b, c))]
        lo, hi = (np.searchsorted(edge_code, codes, side=side) for side in ('left', 'right'))
        if lo[-2] == hi[-2] or lo[-1] == hi[-1]:
            return event_ids, np.zeros((len(event_ids), width), bool)
        edge_ids = np.concatenate([np.arange(i, j) for i, j in zip(lo, hi, strict=True)])
        src, dst = (np.searchsorted(frames, side[edge_ids]) for side in (edge_from, edge_to))
        size = len(frames)
        adjacency = csr_matrix((np.ones(len(src), np.uint8), (src, dst)), shape=(size, size))
        count, labels = connected_components(adjacency, directed=True, connection='strong')
        cond = labels[src] != labels[dst]
        dag = csr_matrix((np.ones(cond.sum(), np.uint8), (labels[src[cond]], labels[dst[cond]])),
                         shape=(count, count))

        @lru_cache(maxsize=64)
        def reachable(component):
            return breadth_first_order(dag, component, directed=True, return_predecessors=False)

        # Distance direction is exactly the 7997 strict-mid attachment direction.
        def attachments(row, frame_ids, entry):
            target = projections[frame_ids]
            query = hq_projections[row]
            if entry:
                bound = np.maximum(query[::2] - target[:, ::2], target[:, 1::2] - query[1::2]).max(axis=1)
            else:
                bound = np.maximum(target[:, ::2] - query[::2], query[1::2] - target[:, 1::2]).max(axis=1)
            candidates = frame_ids[bound <= graph.eps_seam + margin]
            directed = metric.query_costs(hq_features[row], frame_features[candidates])[int(not entry)]
            return candidates[directed <= graph.eps_seam]

        def connects(starts, target):
            target_mask = np.zeros(count, bool)
            target_mask[labels[np.searchsorted(frames, target)]] = True
            starts = np.unique(labels[np.searchsorted(frames, starts)])
            return any(target_mask[reachable(source)].any() for source in starts)

        hit = np.zeros((len(event_ids), width), bool)
        for i, event in enumerate(events[event_ids]):
            target = attachments(event[4], cell_frames[c], False)
            if len(target):
                starts = attachments(event[3], cell_frames[a], True)
                hit[i, 0] = connects(starts, target)
                if recurrent_core is not None:
                    hit[i, 1] = connects(recurrent_core.prefer(starts, True),
                                         recurrent_core.prefer(target, False))
        return event_ids, hit

    for ids, value in executor.map(check, groups.items()):
        retained[ids] = value
    return retained if recurrent_core is not None else retained[:, 0]


def corridor_metrics(graph, xy, grid):
    cells, crossings = corridor(xy, [f.first for f in graph.fragments], [f.last for f in graph.fragments], grid)
    frame_cells = cell_ids(grid, xy[graph.train_rows])
    tube_ids = np.repeat(np.arange(len(graph.fragments)), np.diff(graph.frame_offsets))
    known = frame_cells >= 0
    pairs = np.unique(tube_ids[known] * grid.cells.size + frame_cells[known])
    overlap = np.bincount(pairs % grid.cells.size, minlength=grid.cells.size)
    opened = np.array(grid.open)
    overlap = overlap[np.ravel_multi_index(opened.T, grid.cells.shape)]
    distance = np.linalg.norm(np.diff(xy[graph.train_rows], axis=0), axis=1)
    distance[graph.frame_offsets[1:-1] - 1] = 0.
    return dict(open_cells=len(cells), total_open_cells=len(grid.open),
                directed_transitions=len(crossings & set(grid.sections)), total_transitions=len(grid.sections),
                total_length_m=float(distance.sum()), mean_length_m=float(distance.sum() / len(graph.fragments)),
                mean_overlap=float(overlap.mean()), cell_overlap=overlap,
                missing_cells=sorted(set(grid.open) - cells),
                missing_transitions=sorted(set(grid.sections) - crossings))


def navigation(graphs, metric, frame_features, pair_features, official, random_pairs, beta, executor,
               *, queries=None):
    if queries is None:
        queries = {name: PortGraphQuery(graph) for name, graph in graphs.items()}

    def evaluate(pair):
        a, b = pair
        costs = (metric.query_costs(a, frame_features)[0], metric.query_costs(b, frame_features)[1])
        return {name: path_result(query, costs, beta) for name, query in queries.items()}

    paths = list(executor.map(evaluate, pair_features))
    result = {}
    for name, _query in queries.items():
        results = [path[name] for path in paths]
        tasks = [dict(**record, **path) for record, path in zip(official, results[:5], strict=True)]
        random = [dict(**record, **path) for record, path in zip(random_pairs, results[5:], strict=True)]
        hops = [row['seam_hops'] for row in random if row['reachable']]
        result[name] = dict(tasks=tasks, tasks_reached=sum(r['reachable'] for r in tasks),
                            long_pairs=random, long_reached=len(hops), long_count=len(random),
                            median_seam_hops=float(np.median(hops)) if hops else None, beta=beta)
    return result


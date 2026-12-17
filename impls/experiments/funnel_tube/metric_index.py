"""Native exact radius projection and deterministic capped IQE neighborhoods."""

from contextlib import contextmanager
from ctypes import CDLL, byref, c_double, c_int, c_int64, c_void_p
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class MetricIndex:
    def __init__(self, scratch, metric, features, transition_rows, executor, workers):
        self.metric = metric
        self.features = features
        self.executor = executor
        self.workers = workers
        self.rows = np.ascontiguousarray(transition_rows, dtype=np.int32)
        self.projection = np.empty((len(features), 2 * len(metric.pivots)), dtype=np.float64)

        def project(lo):
            hi = min(lo + 4096, len(features))
            metric.native.port_project(features[lo:hi], hi - lo, metric.pivots, len(metric.pivots),
                                       metric.width, metric.alpha, self.projection[lo:hi])

        list(executor.map(project, range(0, len(features), 4096)))
        magnitude = max(1., abs(float(features.min())), abs(float(features.max())),
                        float(np.max(np.abs(self.projection))))
        self.margin = 128 * metric.width * np.finfo(np.float64).eps * magnitude
        library = Path(scratch) / 'funnel_phase1.so'
        subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O3', '-march=native',
                        '-fopenmp-simd', '-ffp-contract=off', '-shared', '-fPIC',
                        str(Path(__file__).with_name('phase1_index.cpp')), '-o', str(library)],
                       check=True)
        self.native = CDLL(str(library))
        f, d, i, mask = (np.ctypeslib.ndpointer(dtype=dtype, flags='C_CONTIGUOUS')
                         for dtype in (np.float32, np.float64, np.int32, np.bool_))
        for name, args, result in (
            ('funnel_index', [f, d, d, c_int, c_int, c_double, i, c_int], c_void_p),
            ('funnel_free', [c_void_p], None),
            ('funnel_project', [c_void_p, c_void_p, c_int, c_int, mask, c_double, i, d], None),
            ('funnel_top_neighbors', [c_void_p, i, c_int, c_int, c_double, i], None),
            ('funnel_progress', [c_void_p, i, i, c_int, d], None),
            ('funnel_fragment_candidates', [d, c_int, c_int, c_int, c_double, i], c_int),
            ('funnel_bridge_spans', [i, i, i, d, d, c_int, c_int, c_int, c_double, i, d], c_int),
            ('funnel_flux_spans', [i, i, i, i, i, d, d, i, i, mask, c_int, d, d, c_int,
                                   c_double, c_int, c_int, c_double, c_int, i, d], c_int),
            ('funnel_port_distances', [i, i, d, c_int, i, i, i, i, c_int, c_int, d], None),
        ):
            fn = getattr(self.native, name)
            fn.argtypes, fn.restype = args, result
        self.index = self._build(self.rows)
        self.projected = np.empty(len(features), np.int32)
        self.costs = np.empty(len(features), np.float64)

    def _build(self, rows):
        return self.native.funnel_index(self.features, self.projection, self.metric.alpha,
                                        self.metric.width, self.projection.shape[1], self.margin,
                                        rows, len(rows))

    def tube(self, lo, hi):
        return self.row_index(np.arange(lo, hi, dtype=np.int32))

    @contextmanager
    def row_index(self, rows):
        pointer = self._build(np.ascontiguousarray(rows, dtype=np.int32))
        try:
            yield pointer
        finally:
            self.native.funnel_free(pointer)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.native.funnel_free(self.index)

    def project_uncovered(self, tube, covered, radius, *, source=None):
        self.projected.fill(-1)
        pointer, n = (self.index, len(self.rows)) if source is None else source
        batch = max(1, (n + 8 * self.workers - 1) // (8 * self.workers))

        def project(lo):
            self.native.funnel_project(pointer, tube, lo, min(lo + batch, n), covered,
                                       radius, self.projected, self.costs)

        list(self.executor.map(project, range(0, n, batch)))
        rows = np.flatnonzero(self.projected >= 0).astype(np.int32)
        return rows, self.projected[rows], self.costs[rows]

    def bridge_spans(self, backbones, spans, arc, epsilon, max_arc):
        """Nearest symmetric anchor per HQ frame and fragment, including terminal frames."""
        count = len(backbones)
        arc = np.ascontiguousarray(arc, dtype=np.float64)
        mask = np.zeros(len(arc), bool)
        rows, fragments, anchors, costs = [], [], [], []
        with self.row_index(np.arange(len(arc), dtype=np.int32)) as source:
            for fragment, (_, lo, hi, _) in enumerate(backbones):
                with self.tube(lo, hi) as tube:
                    q, u, c = self.project_uncovered(tube, mask, epsilon, source=(source, len(arc)))
                rows.append(q)
                fragments.append(np.full(len(q), fragment, np.int32))
                anchors.append(np.subtract(u, lo, dtype=np.int32))
                costs.append(c)
        rows = np.concatenate(rows)
        indptr = np.r_[0, np.bincount(rows, minlength=len(arc)).cumsum()].astype(np.int32)
        order = np.argsort(rows, kind='stable')
        del rows
        fragments = np.concatenate(fragments)[order]
        anchors = np.concatenate(anchors)[order]
        costs = np.concatenate(costs)[order]

        def scan(span):
            segment, (lo, hi) = span
            ids = np.empty((count * (count - 1), 6), np.int32)
            weights = np.empty((len(ids), 3))
            size = self.native.funnel_bridge_spans(indptr, fragments, anchors, costs, arc,
                                                   lo, hi, count, max_arc, ids, weights)
            table = np.empty((size, 10))
            table[:, 0] = segment
            table[:, 1:7] = ids[:size]
            table[:, 7:] = weights[:size]
            return table

        return np.concatenate(list(self.executor.map(scan, enumerate(spans))))

    def port_distances(self, graph, entries, exits):
        """Exact directed SSSP, stopping after the requested ports have settled."""
        output = np.empty(len(entries))
        if not len(entries):
            return output
        entries = np.ascontiguousarray(entries, dtype=np.int32)
        exits = np.ascontiguousarray(exits, dtype=np.int32)
        order = np.argsort(entries, kind='stable').astype(np.int32)
        sorted_entries = entries[order]
        cuts = np.r_[0, np.flatnonzero(sorted_entries[1:] != sorted_entries[:-1]) + 1, len(order)].astype(np.int32)
        groups = len(cuts) - 1
        batch = max(32, (groups + self.workers * 8 - 1) // (self.workers * 8))

        def scan(lo):
            self.native.funnel_port_distances(graph.indptr, graph.indices, graph.data, graph.shape[0],
                                               entries, exits, order, cuts, lo, min(lo + batch, groups), output)

        list(self.executor.map(scan, range(0, groups, batch)))
        return output

    def flux_spans(self, backbones, spans, arc, epsilon, max_arc, passed, graph, cache, core, detour):
        """Search every HQ span and materialize only actionable IQE witnesses."""
        mask = np.zeros(len(arc), bool)
        rows, fragments, anchors, costs = [], [], [], []
        with self.row_index(np.arange(len(arc), dtype=np.int32)) as source:
            for fragment, (_, lo, hi, _) in enumerate(backbones):
                key = int(lo), int(hi)
                if key not in cache:
                    with self.tube(lo, hi) as tube:
                        cache[key] = self.project_uncovered(tube, mask, epsilon,
                                                            source=(source, len(arc)))
                q, u, c = cache[key]
                rows.append(q)
                fragments.append(np.full(len(q), fragment, np.int32))
                anchors.append(np.subtract(u, lo, dtype=np.int32))
                costs.append(c)
        rows = np.concatenate(rows)
        indptr = np.r_[0, np.bincount(rows, minlength=len(arc)).cumsum()].astype(np.int32)
        order = np.argsort(rows, kind='stable')
        fragments, anchors, costs = (np.concatenate(values)[order]
                                     for values in (fragments, anchors, costs))
        positions = graph.frame_offsets[fragments] + anchors
        packed = graph.frame_offsets[graph.ports[:, 0]] + graph.ports[:, 1]
        previous = (np.searchsorted(packed, positions, side='right') - 1).astype(np.int32)
        following = np.searchsorted(packed, positions).astype(np.int32)
        arc = np.ascontiguousarray(arc, dtype=np.float64)
        passed = np.r_[0, passed.cumsum(dtype=np.int32)].astype(np.int32)
        walk, distances = np.empty(0), np.empty(0)
        if detour:
            arc_at_ports = graph.arc[packed]
            walk = np.column_stack((arc_at_ports[following] - graph.arc[positions],
                                    graph.arc[positions] - arc_at_ports[previous]))
            n = len(packed)
            edges = graph.edges
            adjacency = csr_matrix((edges['weight'], (edges['source'], edges['target'])), shape=(n, n))
            distances = np.empty((n, n))

            def distance_block(lo):
                hi = min(lo + 32, n)
                distances[lo:hi] = dijkstra(adjacency, directed=True, indices=np.arange(lo, hi))

            list(self.executor.map(distance_block, range(0, n, 32)))

        def scan(window):
            segment, lo, hi = window
            capacity = 64 if detour else 1024
            while True:
                ids = np.empty((capacity, 6), np.int32)
                weights = np.empty((capacity, 5))
                size = self.native.funnel_flux_spans(indptr, fragments, anchors, previous, following,
                                                    costs, arc, passed, core.labels, core.reach,
                                                    len(core.sizes), walk, distances, len(packed) if detour else 0,
                                                    epsilon, lo, hi, max_arc, capacity, ids, weights)
                if size >= 0:
                    break
                capacity = -size
            table = np.empty((size, 12))
            table[:, 0] = segment
            table[:, 1:7] = ids[:size]
            table[:, 7:] = weights[:size]
            return table

        def windows():
            for segment, (lo, hi) in enumerate(spans):
                while lo + 1 < hi:
                    stop = lo + np.searchsorted(arc[lo:hi], arc[lo] + 2 * max_arc, side='right')
                    yield segment, lo, stop
                    if stop == hi:
                        break
                    lo += max(1, np.searchsorted(arc[lo:stop], arc[lo] + max_arc, side='right') - 1)

        tables = list(self.executor.map(scan, windows()))
        return np.concatenate(tables) if tables else np.empty((0, 12))

    def neighbors(self, rows, radius, budget, tube=None):
        rows = np.ascontiguousarray(rows, dtype=np.int32)
        output = np.empty((len(rows), budget), np.int32)
        if not len(rows):
            return output
        batch = max(64, min(1024, (len(rows) + self.workers - 1) // self.workers))
        index = self.index if tube is None else tube

        def query(lo):
            hi = min(lo + batch, len(rows))
            self.native.funnel_top_neighbors(index, rows[lo:hi], hi - lo, budget, radius,
                                              output[lo:hi])

        list(self.executor.map(query, range(0, len(rows), batch)))
        return output

    def exact_neighbors(self, row, radius):
        """Uncapped independent radius scan for calibration-parity witnesses."""
        candidates = self.rows
        for dim, center in enumerate(self.projection[row]):
            candidates = candidates[np.abs(self.projection[candidates, dim] - center) <= radius + self.margin]
        forward, reverse = self.metric.query_costs(self.features[row], self.features[candidates])
        costs = np.maximum(forward, reverse)
        keep = costs <= radius
        return candidates[keep][np.lexsort((candidates[keep], costs[keep]))]

    def progress(self, source, goals):
        source = np.ascontiguousarray(source, dtype=np.int32)
        goals = np.ascontiguousarray(goals, dtype=np.int32)
        result = np.empty(len(source))
        batch = max(512, (len(source) + self.workers - 1) // self.workers)

        def score(lo):
            hi = min(lo + batch, len(source))
            self.native.funnel_progress(self.index, source[lo:hi], goals[lo:hi], hi - lo, result[lo:hi])

        if len(source) <= batch:
            score(0)
        else:
            list(self.executor.map(score, range(0, len(source), batch)))
        return result


class FunnelBandMetric:
    """Invoke the unchanged IQE contact-band kernel only for feasible fragment pairs."""

    def __init__(self, index, selected_rows, *, cached_bands=None, endpoint_bands=()):
        self.index = index
        self.metric = index.metric
        self.paired = self.metric.paired
        self.projections = index.projection[selected_rows]
        self.cached_bands = {} if cached_bands is None else cached_bands
        self.endpoint_bands = endpoint_bands

    def pair_bands(self, features, offsets, thresholds):
        eps = np.asarray(thresholds, dtype=np.float64)
        dims = self.projections.shape[1]
        bound = eps[-1] + self.index.margin
        records, boxes = [], []
        for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
            p = self.projections[lo:hi]
            blocks = [p] + [p[i:i + 16] for i in range(0, len(p), 16)]
            limits = np.array([(block.min(axis=0), block.max(axis=0)) for block in blocks])
            boxes.append(limits[0])
            records.append((features[lo:hi], int(hi - lo), p, limits))
        boxes = np.asarray(boxes)

        def scan(source):
            possible = np.empty(len(records) - source - 1, dtype=np.int32)
            length = self.index.native.funnel_fragment_candidates(boxes, len(records), dims,
                                                                 source, bound, possible)
            pair_ids, costs = np.empty((256, 4), np.int32), np.empty((256, 2))
            bands, exact, evaluated = [], 0, c_int64()
            additions = {}
            for target in possible[:length]:
                key = (source, int(target))
                if key in self.cached_bands:
                    bands.extend(self.cached_bands[key])
                    continue
                args = (*records[source], *records[target], dims, self.metric.width, self.metric.alpha,
                        eps, len(eps), self.index.margin)
                size = self.metric.native.port_bands(*args, len(pair_ids), pair_ids, costs, byref(evaluated))
                if size < 0:
                    pair_ids, costs = np.empty((-size, 4), np.int32), np.empty((-size, 2))
                    size = self.metric.native.port_bands(*args, len(pair_ids), pair_ids, costs, byref(evaluated))
                exact += evaluated.value
                pair = []
                for (rung, reverse, i, j), (d, c) in zip(pair_ids[:size], costs[:size], strict=True):
                    a, b = (int(target), source) if reverse else (source, int(target))
                    pair.append((rung, a, b, i, j, d, c))
                additions[key] = pair
                bands.extend(pair)
            return bands, length, exact, additions

        self.last_scan = dict(exact_pairs=0, compatible_fragment_pairs=0, margin=self.index.margin,
                              unordered_fragment_pairs=len(records) * (len(records) - 1) // 2)
        seen = set()
        for bands, length, exact, additions in self.index.executor.map(scan, range(len(records))):
            self.cached_bands.update(additions)
            self.last_scan['compatible_fragment_pairs'] += length
            self.last_scan['exact_pairs'] += exact
            for band in bands:
                seen.add(band[:5])
                yield band
        for band in self.endpoint_bands:
            if band[:5] not in seen:
                seen.add(band[:5])
                yield band


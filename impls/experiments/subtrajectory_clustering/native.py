"""Python bindings and the exact landmark index for cached IQE embeddings."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import CDLL, c_double, c_int, c_int64
from pathlib import Path
import os
import subprocess

import numpy as np

from impls.experiments.pre_test.run import chunks
from impls.metrics.iqe import symmetric_cost


class Kernels:
    def __init__(self, directory):
        source = Path(__file__).with_name('kernels.cpp')
        library = Path(directory) / 'iqe_clustering.so'
        subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O3', '-march=native',
                        '-mprefer-vector-width=512', '-fopenmp-simd', '-ffp-contract=off',
                        '-fPIC', '-shared', str(source), '-o', str(library)], check=True)
        self.native = CDLL(str(library.resolve()))
        f, d, i, u, b = (np.ctypeslib.ndpointer(dtype=kind, flags='C_CONTIGUOUS')
                        for kind in (np.float32, np.float64, np.int32, np.uint8, np.int8))
        n, x = c_int, c_double
        prefix = [f, d, n, d, n, n, n, i, d, d, i, i, i, n, n, n, n, n, x, x]
        bindings = {
            'iqe_project': ([f, n, f, n, n, d, d], None),
            'iqe_adjacent': ([f, n, n, d, d], None),
            'iqe_directed': ([f, f, n, d], x),
            'iqe_cotravel': (prefix + [n, u], c_int64),
            'iqe_trimmed_matches': (prefix + [d, x, x, x, x, i], c_int64),
            'iqe_trimmed': ([u, n, n, i], n),
            'iqe_choose': ([f, n, d, n, i, n, i, n, n, n, x, n, n, i], None),
            'iqe_frechet': ([f, d, n, n, d, n, n, n, n, x, x, n, i, i], x),
            'iqe_port_costs': ([f, n, d, f, n, d, n, n, d, x, x, d], None),
            'iqe_chords': ([f, f, n, b, n, n, x, x, x, u], None),
        }
        for name, (argtypes, restype) in bindings.items():
            fn = getattr(self.native, name)
            fn.argtypes, fn.restype = argtypes, restype

    def trimmed(self, feasible):
        feasible = np.ascontiguousarray(feasible, dtype=np.uint8)
        pairs = np.empty((feasible.shape[1], 2), dtype=np.int32)
        count = self.native.iqe_trimmed(feasible, *feasible.shape, pairs)
        return pairs[:count]

    def chords(self, left, right, grid):
        result = np.empty(len(left), dtype=np.uint8)
        ox, oy = -grid.offset - grid.unit / 2
        self.native.iqe_chords(np.ascontiguousarray(left, dtype=np.float32),
                               np.ascontiguousarray(right, dtype=np.float32), len(left),
                               grid.cells, *grid.cells.shape, ox, oy, grid.unit, result)
        return result


def fps(features, seed, alpha, count):
    rng = np.random.default_rng(seed)
    candidates = rng.choice(len(features), min(4096, len(features)), replace=False)
    if len(candidates) < count:
        raise ValueError('Fewer IQE rows than FPS pivots')
    reference = features[candidates]
    indices = [0]
    nearest = np.full(len(reference), np.inf)
    while len(indices) < count:
        i = indices[-1]
        np.minimum(nearest, symmetric_cost(reference[i:i + 1], reference, alpha)[0], out=nearest)
        nearest[i] = -np.inf
        indices.append(int(nearest.argmax()))
    return candidates[indices]


class DistanceIndex:
    """All addressing is by frame/segment index. No geometric observations enter this class."""

    def __init__(self, kernel, executor, features, alpha, pivots, starts, ends, episodes,
                 chunk_frames=16_384, task_batches=128):
        self.kernel, self.executor, self.features, self.alpha = kernel, executor, features, alpha
        self.native = kernel.native
        self.width, self.dims = features.shape[-1], 2 * len(pivots)
        self.pivots = features[pivots]
        self.margin = 128 * self.width * np.finfo(np.float64).eps * max(
            1., abs(float(features.min())), abs(float(features.max())))
        self.projection = self.project(features)
        increments = np.empty(len(features) - 1, dtype=np.float64)

        def adjacent(bounds):
            a, b = bounds
            self.native.iqe_adjacent(features[a:b + 1], b - a, self.width, alpha, increments[a:b])

        list(executor.map(adjacent, self.blocks(len(increments), 16384)))
        self.arc = np.r_[0., increments.cumsum()]
        self.groups = []
        # The pool is an inclusive ledger. Adjacent segments can share their boundary row.
        # Index consecutive nonoverlapping spans together so every ledger row keeps its segment ID.
        breaks = np.r_[0, np.flatnonzero(starts[1:] != ends[:-1] + 1) + 1, len(starts)]
        for a, b in zip(breaks[:-1], breaks[1:]):
            offsets = np.r_[starts[a:b], ends[b - 1] + 1].astype(np.int32)
            for l, r in chunks(offsets, chunk_frames):
                first, last = int(offsets[l]), int(offsets[r])
                segment_offsets = offsets[l:r + 1] - first
                projected = self.projection[first:last]
                key = int(projected[::23].std(axis=0).argmax())
                order = np.argsort(projected[:, key]).astype(np.int32)
                sorted_proj = projected[order]
                segments = np.repeat(np.arange(r - l, dtype=np.int32), np.diff(segment_offsets))
                self.groups.append((int(a + l), int(a + r), first, last, order,
                                    np.ascontiguousarray(sorted_proj[:, key]), sorted_proj,
                                    segment_offsets, segments, episodes[a + l:a + r], key))
        # Interleaving groups spreads short groups caused by ledger overlaps across workers.
        self.groups.sort(key=lambda g: g[3] - g[2], reverse=True)
        batch_count = min(task_batches, len(self.groups))
        self.batches = [self.groups[k::batch_count] for k in range(batch_count)]

    @staticmethod
    def blocks(length, size):
        return [(a, min(a + size, length)) for a in range(0, length, size)]

    def project(self, features):
        projection = np.empty((len(features), self.dims), dtype=np.float64)

        def fill(bounds):
            a, b = bounds
            self.native.iqe_project(features[a:b], b - a, self.pivots, len(self.pivots),
                                    self.width, self.alpha, projection[a:b])

        list(self.executor.map(fill, self.blocks(len(features), 8192)))
        return projection

    def length(self, first, last):
        return self.arc[last] - self.arc[first]

    def net(self, first, last):
        return self.native.iqe_directed(self.features[first], self.features[last], self.width, self.alpha)

    def arguments(self, group, first, last, episode, eps):
        a, b, lo, hi, order, keys, projection, offsets, segments, episodes, key = group
        return (self.features, self.projection, self.width, self.alpha, first, last - first + 1, episode,
                order, keys, projection, offsets, segments, episodes, hi - lo, b - a, lo, key,
                self.dims, eps, self.margin)

    def cotravel(self, seed, segment_count, eps, delta):
        out = np.zeros((segment_count, seed.last - seed.first + 1 - delta), dtype=np.uint8)

        def score(group):
            a, b, *_ = group
            return self.native.iqe_cotravel(*self.arguments(group, seed.first, seed.last, seed.episode, eps),
                                           delta, out[a:b])

        return out, sum(self.executor.map(lambda batch: sum(map(score, batch)), self.batches))

    def choose(self, first, support, uncovered, left, right, rules, arm):
        selected = np.full(3, -1, dtype=np.int32)
        self.native.iqe_choose(self.features, self.width, self.alpha, first, support, len(support),
                               uncovered, left, right, rules.min_center_frames, rules.min_center_net,
                               rules.min_support, arm == 'longest_first', selected)
        return tuple(map(int, selected))

    def trimmed_matches(self, seed, rules, eta_offset):
        arc = self.length(seed.first, seed.last)

        def score(group):
            a, _, lo, hi, _, _, _, _, segments, *_ = group
            matches = np.full(hi - lo, -1, dtype=np.int32)
            count = self.native.iqe_trimmed_matches(
                *self.arguments(group, seed.first, seed.last, seed.episode, rules.eps),
                self.arc, arc / rules.length_ratio_alpha, arc * rules.length_ratio_alpha,
                rules.member_min_eta, eta_offset, matches)
            ends = np.flatnonzero(matches >= 0)
            return zip(a + segments[ends], matches[ends], lo + ends), count

        windows, evaluated = [], 0
        for batch in self.executor.map(lambda groups: list(map(score, groups)), self.batches):
            for candidates, count in batch:
                windows.extend(candidates)
                evaluated += count
        return windows, evaluated

    def frechet(self, left, right, eps, trace=False):
        rows, cols = left.last - left.first + 1, right.last - right.first + 1
        path = np.empty((rows + cols - 1 if trace else 0, 2), dtype=np.int32)
        length = np.zeros(1, dtype=np.int32)
        value = self.native.iqe_frechet(self.features, self.projection, self.dims, self.width, self.alpha,
                                        left.first, rows, right.first, cols, eps, self.margin, trace,
                                        path, length)
        return (value, path[:length[0]][::-1]) if trace else value

    def port_costs(self, left, lp, right, rp, eps):
        costs = np.empty((len(left), len(right)), dtype=np.float64)
        self.native.iqe_port_costs(left, len(left), lp, right, len(right), rp, self.dims, self.width,
                                   self.alpha, eps, self.margin, costs)
        return costs

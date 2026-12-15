"""Native CPU IQE scoring for reusable port graphs and encoded query states."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import CDLL, POINTER, byref, c_double, c_int, c_int64
from pathlib import Path
import os
import subprocess

import numpy as np


class IQEPortMetric:
    def __init__(self, scratch, alpha, pivots, *, workers=1):
        self.alpha = np.ascontiguousarray(alpha, dtype=np.float64)
        self.pivots = np.ascontiguousarray(pivots, dtype=np.float32)
        self.width = self.pivots.shape[-1]
        self.workers = workers
        if (self.pivots.ndim != 3 or self.pivots.shape[1] != 2 or not len(self.pivots)
                or not self.width or not np.isfinite(self.pivots).all()
                or self.alpha.shape != (2,) or not ((0 <= self.alpha) & (self.alpha <= 1)).all()
                or workers < 1):
            raise ValueError('Expected finite two-head IQE pivots and valid alpha')
        source = Path(__file__).with_name('port_graph_kernel.cpp')
        library = Path(scratch) / 'port_graph.so'
        subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O3', '-march=native',
                        '-fopenmp-simd', '-ffp-contract=off', '-shared', '-fPIC',
                        str(source), '-o', str(library)], check=True)
        self.native = CDLL(str(library.resolve()))
        f, d, i = (np.ctypeslib.ndpointer(dtype=kind, flags='C_CONTIGUOUS')
                   for kind in (np.float32, np.float64, np.int32))
        n, x = c_int, c_double
        for name, arguments, result in (
            ('port_paired', [f, f, n, n, d, d], None),
            ('port_query_costs', [f, f, n, n, d, d], None),
            ('port_project', [f, n, f, n, n, d, d], None),
            ('port_bands', [f, n, d, d, f, n, d, d, n, n, d, d, n, x,
                            n, i, d, POINTER(c_int64)], n),
        ):
            fn = getattr(self.native, name)
            fn.argtypes, fn.restype = arguments, result

    def paired(self, left, right):
        if left.shape != right.shape:
            raise ValueError('Expected aligned IQE embeddings')
        out = np.empty((len(left), 2), dtype=np.float64)
        self.native.port_paired(self._frames(left), self._frames(right), len(left), self.width, self.alpha, out)
        return out.T

    def query_costs(self, state, frames):
        """Return state-to-frame and frame-to-state IQE distances."""
        out = np.empty((len(frames), 2), dtype=np.float64)
        self.native.port_query_costs(self._frames(np.asarray(state)[None]), self._frames(frames),
                                     len(frames), self.width, self.alpha, out)
        return out.T

    def _frames(self, frames):
        frames = np.ascontiguousarray(frames, dtype=np.float32)
        if frames.ndim != 3 or frames.shape[1:] != (2, self.width):
            raise ValueError('Unexpected IQE embedding shape')
        return frames

    def pair_bands(self, features, offsets, thresholds):
        frames = self._frames(features)
        if not np.isfinite(frames).all():
            raise ValueError('Nonfinite fragment embeddings')
        eps = np.ascontiguousarray(thresholds, dtype=np.float64)
        dims = 2 * len(self.pivots)
        margin = 128 * self.width * np.finfo(np.float64).eps * max(
            1., abs(float(frames.min())), abs(float(frames.max())),
            abs(float(self.pivots.min())), abs(float(self.pivots.max())))
        projection = np.empty((len(frames), dims), dtype=np.float64)
        self.last_scan = dict(exact_pairs=0, unordered_fragment_pairs=0, margin=margin)

        def project(lo):
            hi = min(lo + 4096, len(frames))
            self.native.port_project(frames[lo:hi], hi - lo, self.pivots, len(self.pivots),
                                     self.width, self.alpha, projection[lo:hi])

        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            list(executor.map(project, range(0, len(frames), 4096)))
            records = []
            for lo, hi in zip(offsets[:-1], offsets[1:]):
                proj = projection[lo:hi]
                blocks = [proj] + [proj[i:i + 16] for i in range(0, len(proj), 16)]
                boxes = np.array([(block.min(axis=0), block.max(axis=0)) for block in blocks])
                records.append((frames[lo:hi], int(hi - lo), proj, boxes))

            def scan(source):
                bands = []
                indices, costs = np.empty((256, 4), np.int32), np.empty((256, 2))
                evaluated = c_int64()
                total = 0
                for target in range(source + 1, len(records)):
                    args = (*records[source], *records[target], dims, self.width, self.alpha,
                            eps, len(eps), margin)
                    count = self.native.port_bands(*args, len(indices), indices, costs, byref(evaluated))
                    if count < 0:
                        indices, costs = np.empty((-count, 4), np.int32), np.empty((-count, 2))
                        count = self.native.port_bands(*args, len(indices), indices, costs, byref(evaluated))
                    total += evaluated.value
                    for (rung, reverse, r, c), (d, s) in zip(indices[:count].tolist(), costs[:count].tolist()):
                        a, b = (target, source) if reverse else (source, target)
                        bands.append((rung, a, b, r, c, d, s))
                return bands, total

            for source, (bands, total) in enumerate(executor.map(scan, range(len(records)))):
                self.last_scan['exact_pairs'] += total
                self.last_scan['unordered_fragment_pairs'] += len(records) - source - 1
                yield from bands

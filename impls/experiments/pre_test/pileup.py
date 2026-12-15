"""Exact threshold membership and one-dimensional trajectory statistics."""
from ctypes import CDLL, c_double, c_float, c_int, c_int8, c_int32, c_int64, c_uint8
from pathlib import Path
import os
import subprocess

import numpy as np

from impls.metrics.iqe import symmetric_cost

LEVELS = 4
LANDMARKS = 8


class Kernels:
    def __init__(self, directory, architecture='native'):
        source = Path(__file__).with_name('kernels.cpp')
        library = Path(directory) / 'kernels.so'
        subprocess.run([os.environ.get('CXX', 'g++'), '-O3', f'-march={architecture}',
                        '-mprefer-vector-width=512', '-fopenmp-simd', '-ffp-contract=off',
                        '-fPIC', '-shared', str(source), '-o', str(library)], check=True)
        native = CDLL(str(library.resolve()))
        f, d, i, b, u, n = (np.ctypeslib.ndpointer(dtype=kind, flags='C_CONTIGUOUS')
                             for kind in (c_float, c_double, c_int32, c_int8, c_uint8, c_int64))
        native.project.argtypes = [f, c_int, f, c_int, d, d]
        native.project.restype = None
        native.score.argtypes = [f, d, c_int, f, d, d, i, i, c_int, c_int, c_int, c_int, c_int,
                                 d, d, c_double, u, u]
        native.score.restype = c_int64
        native.cotravel.argtypes = [u, u, c_int, i, c_int, c_int, u]
        native.cotravel.restype = None
        native.audit_chords.argtypes = [u, f, c_int, f, c_int, b, c_int, c_int, c_double, c_double,
                                       c_double, i, n]
        native.audit_chords.restype = None
        self.native = native

    def project(self, frames, landmarks, alpha, output):
        self.native.project(frames, len(frames), landmarks, frames.shape[-1], alpha, output)

    def score(self, query, projection, chunk, skip, alpha, eps, margin):
        bins = np.empty((len(query), len(chunk['features'])), dtype=np.uint8)
        hits = np.empty((len(query), len(chunk['offsets']) - 1), dtype=np.uint8)
        evaluated = self.native.score(
            query, projection, len(query), chunk['features'], chunk['projection'], chunk['keys'],
            chunk['order'], chunk['segments'], bins.shape[1], hits.shape[1], skip, chunk['key'],
            query.shape[-1], alpha, eps, margin, bins, hits)
        return bins, hits, evaluated

    def cotravel(self, bins, hits, offsets, delta):
        membership = np.empty((len(bins) - delta, len(offsets) - 1), dtype=np.uint8)
        self.native.cotravel(bins, hits, len(bins), offsets, membership.shape[1], delta, membership)
        return membership

    def chord_counts(self, bins, query_xy, target_xy, target_cells, grid):
        counts = np.zeros((LEVELS, 4), dtype=np.int64)
        ox, oy = -grid.offset - grid.unit / 2
        self.native.audit_chords(bins, query_xy, len(query_xy), target_xy, len(target_xy),
                                 grid.cells, *grid.cells.shape, ox, oy, grid.unit, target_cells, counts)
        return counts


def choose_landmarks(features, seed, alpha):
    rng = np.random.default_rng(seed)
    reference = features[rng.choice(len(features), min(4096, len(features)), replace=False)]
    indices = [0]
    nearest = np.full(len(reference), np.inf)
    for _ in range(LANDMARKS - 1):
        distance = symmetric_cost(reference[indices[-1]:indices[-1] + 1], reference, alpha)[0]
        np.minimum(nearest, distance, out=nearest)
        indices.append(int(nearest.argmax()))
    return reference[indices]


def score_chunk(features, projection, offsets, key):
    offsets = np.asarray(offsets, dtype=np.int32)
    order = np.argsort(projection[:, key]).astype(np.int32)
    return dict(features=features[order], projection=projection[order],
                keys=np.ascontiguousarray(projection[order, key]), order=order, offsets=offsets,
                segments=np.repeat(np.arange(len(offsets) - 1, dtype=np.int32), np.diff(offsets)),
                key=key)


def profiles(membership, window):
    """Eligible Jaccard excludes edges without both windows."""
    length = len(membership)
    support = np.empty((LEVELS, length), dtype=np.int32)
    jaccard = np.full((LEVELS, length), np.nan)
    empty = np.zeros((LEVELS, length), dtype=bool)
    if length > 2 * window:
        left, right = membership[:-2 * window], membership[2 * window:]
        both, either = np.maximum(left, right), np.minimum(left, right)
    for level in range(LEVELS):
        support[level] = (membership <= level).sum(axis=1)
        if length > 2 * window:
            union = (either <= level).sum(axis=1)
            interior = slice(window, -window)
            empty[level, interior] = union == 0
            jaccard[level, interior] = np.divide(
                (both <= level).sum(axis=1), union, out=np.ones(len(union)), where=union != 0)
    return support, jaccard, empty


def intervals(membership, gap):
    """Yield per-threshold rows (target id, inclusive start, inclusive stop)."""
    for level in range(LEVELS):
        target, frame = np.nonzero(membership.T <= level)
        if not len(target):
            yield np.empty((0, 3), dtype=np.int32)
            continue
        cuts = np.flatnonzero((np.diff(target) != 0) | (np.diff(frame) > gap + 1))
        starts, ends = np.r_[0, cuts + 1], np.r_[cuts, len(target) - 1]
        yield np.column_stack((target[starts], frame[starts], frame[ends])).astype(np.int32)


def quantiles(values):
    return np.quantile(values, [.1, .5, .9]).tolist() if len(values) else [None] * 3


def auroc(positive, negative):
    """Probability a positive Jaccard is lower, with half credit for ties."""
    if not len(positive) or not len(negative):
        return None
    negative = np.sort(negative)
    above = len(negative) - np.searchsorted(negative, positive, side='right')
    equal = len(negative) - np.searchsorted(negative, positive) - above
    return float((above + .5 * equal).mean() / len(negative))

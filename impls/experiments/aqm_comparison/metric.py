"""Reuse the 8095 restoration and directed cached-feature reduction."""
import ctypes
import subprocess
from pathlib import Path

import numpy as np

from impls.experiments.metric_test.scoring import restore
from impls.experiments.trajectory_audit.preprocess_run import DEFAULT as P0_CONFIG
from impls.runtime.artifacts import read, sha

SOURCE = Path(__file__).resolve().parents[3]
BODIES = ('point', 'ant', 'humanoid')
METHODS = ('gcbc', 'gciql', 'gcivl')
LIMITS = dict(point=1000, ant=1000, humanoid=4000)
EVAL_SEED = 1874364848


def metric_inputs(body, *, training, datasets, baseline, aqm_networks):
    paths = dict(checkpoint=training / body / 'metric/iqe-1000000.msgpack',
                 archive=datasets / f'{body}maze-giant-stitch-v0.npz',
                 official_aqm=aqm_networks)
    hashes = {key: sha(path) for key, path in paths.items()}
    for method in METHODS:
        expected = read(baseline / body / method / 'inputs.json')['sha256']
        if any(expected[key] != value for key, value in hashes.items()):
            raise ValueError(f'8095 metric input SHA-256 mismatch for {body}/{method}')
    return paths, hashes


def restore_metric(checkpoint, observations, aqm_networks):
    return restore(checkpoint, aqm_networks, read(P0_CONFIG)['checkpoint'], observations)


def compile_kernel(destination):
    subprocess.run(['g++', '-std=c++17', '-O3', '-march=native', '-ffp-contract=off',
                    '-fopenmp-simd', '-shared', '-fPIC', '-I', str(SOURCE),
                    str(Path(__file__).with_name('kernel.cpp')), '-o', str(destination)], check=True)


class Kernel:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
        integer = ctypes.c_int
        self.library.pairwise.argtypes = [f32, f32, integer, integer, integer,
                                          f64, ctypes.c_bool, f64]
        self.library.pairwise.restype = None
        self.library.retain.argtypes = [f64, integer, ctypes.c_double, i32, f64]
        self.library.retain.restype = integer
        self.library.shortest_paths.argtypes = [f64, integer]
        self.library.shortest_paths.restype = None

    def pairwise(self, left, right=None, *, alpha):
        a = np.ascontiguousarray(left, dtype=np.float32)
        b = a if right is None else np.ascontiguousarray(right, dtype=np.float32)
        alpha = np.ascontiguousarray(alpha, dtype=np.float64)
        if a.ndim != 3 or a.shape[1] != 2 or a.shape[1:] != b.shape[1:] or alpha.shape != (2,):
            raise ValueError('Expected two width-matched IQE heads')
        out = np.empty((len(a), len(b)), dtype=np.float64)
        self.library.pairwise(a, b, len(a), len(b), a.shape[-1], alpha, right is None, out)
        return out

    def retain(self, distances, radius):
        matrix = np.ascontiguousarray(distances, dtype=np.float64)
        order = np.empty(len(matrix), dtype=np.int32)
        energy = np.empty(1, dtype=np.float64)
        count = self.library.retain(matrix, len(matrix), radius, order, energy)
        return order[:count], float(energy[0])

    def shortest_paths(self, weights):
        scores = np.array(weights, dtype=np.float64, order='C', copy=True)
        self.library.shortest_paths(scores, len(scores))
        return scores

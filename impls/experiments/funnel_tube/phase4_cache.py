"""Publish rollout caches that pass the frozen evaluator's encoder witness check."""

import argparse
import os
from pathlib import Path
import shutil

import numpy as np

from impls.data.episodes import load_stitch_observations
from impls.experiments.metric_test.scoring import restore
from impls.experiments.trajectory_audit.preprocess_run import DEFAULT as P0_CONFIG
from impls.graphs.port_graph import PortGraph
from impls.runtime.artifacts import read, sha, write

from .phase3_eval import graph_root
from .phase4_eval import BODIES, METHODS


def check_witnesses(path, frame_index, pivots, expected):
    cached = np.load(path, mmap_mode='r', allow_pickle=False)
    original = cached[frame_index]
    close = np.isclose(expected, original, rtol=1e-4, atol=1e-4)
    repair = ~close.all(axis=(1, 2))
    ids = frame_index[repair]
    if np.isin(ids, pivots).any():
        raise ValueError('Encoder witness repair would change a locked training pivot')
    return cached, ids, expected[repair], dict(witness_rows=len(frame_index), repaired_rows=len(np.unique(ids)),
                                               roundoff_elements=int((~close).sum()),
                                               max_witness_abs_delta=float(np.abs(expected - original).max()))


def expose(args, body, method, observations, checkpoint, configuration):
    key = f'{body}/{method}'
    source = graph_root(args.offline_root, method, 0.) / body
    zero = graph_root(args.output, method, 0.) / body
    bias = graph_root(args.output, method, 5.) / body
    for dest, weight in ((zero, 0.), (bias, 5.)):
        origin = graph_root(args.offline_root, method, weight) / body
        dest.mkdir(parents=True, exist_ok=True)
        for name in ('graph.npz', 'summary.json', 'inputs.json', 'iqe_feature_index.npz'):
            os.link(origin / name, dest / name)
    graph = PortGraph.load(zero / 'graph.npz')
    rows = graph.train_rows
    states = observations[rows]
    encode, _ = restore(checkpoint, args.aqm_networks, configuration, states)
    indices = np.linspace(0, len(rows) - 1, 24, dtype=int)
    expected, alpha_actual = encode(states[indices])
    with np.load(zero / 'iqe_feature_index.npz', allow_pickle=False) as index:
        row_index, pivot_rows = index['train_rows'], index['pivot_train_rows']
        np.testing.assert_array_equal(index['alpha'], alpha_actual)
    witness = np.searchsorted(row_index, rows[indices])
    np.testing.assert_array_equal(row_index[witness], rows[indices])
    pivots = np.searchsorted(row_index, pivot_rows)
    np.testing.assert_array_equal(row_index[pivots], pivot_rows)
    input_file = source / 'iqe_features.npy'
    cached, repair_ids, values, details = check_witnesses(input_file, witness, pivots, np.asarray(expected))
    output_file = zero / 'iqe_features.npy'
    if len(repair_ids):
        pending = output_file.with_suffix('.tmp.npy')
        destination = np.lib.format.open_memmap(pending, mode='w+', dtype=cached.dtype, shape=cached.shape)
        destination[:] = cached
        destination[repair_ids] = values
        destination.flush()
        del destination
        pending.replace(output_file)
    else:
        os.link(input_file, output_file)
    final = np.load(output_file, mmap_mode='r', allow_pickle=False)
    np.testing.assert_allclose(expected, final[witness], rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(final[pivots], cached[pivots])
    os.link(output_file, bias / output_file.name)
    hashes = {name: sha(zero / file) for name, file in (('graph', 'graph.npz'),
                                                        ('index', 'iqe_feature_index.npz'),
                                                        ('features', 'iqe_features.npy'))}
    previous = args.offline_root / 'closed-loop' / 'ergodic-vanilla' / key
    reused = False
    if (previous / 'status.json').is_file() and read(previous / 'status.json')['status'] == 'completed':
        prior = read(previous / 'inputs.json')['sha256']
        if all(prior[name] == digest for name, digest in hashes.items()):
            shutil.copytree(previous, args.output / 'closed-loop' / 'ergodic-vanilla' / key,
                            copy_function=os.link)
            reused = True
    return dict(**details, repaired_train_rows=np.unique(row_index[repair_ids]),
                original_features_sha256=sha(input_file) if len(repair_ids) else hashes['features'],
                rollout_sha256=hashes, reused_vanilla=reused)


def prepare(args):
    completion = args.output / 'rollout-cache-audit.json'
    if completion.is_file():
        for key, info in read(completion).items():
            body, method = key.split('/')
            for weight in (0., 5.):
                directory = graph_root(args.output, method, weight) / body
                assert sha(directory / 'iqe_features.npy') == info['rollout_sha256']['features']
        return
    config = args.offline_root / 'effective-config.json'
    write(args.output / 'effective-config.json', read(config))
    write(args.output / 'closed-loop-parameters.json', read(args.offline_root / 'closed-loop-parameters.json'))
    configuration = read(P0_CONFIG)['checkpoint']
    details = {}
    for body in BODIES:
        archive = args.datasets / f'{body}maze-giant-stitch-v0.npz'
        observations = load_stitch_observations(archive, body)[0]
        checkpoint = args.training / body / 'metric/iqe-1000000.msgpack'
        for method in METHODS:
            key = f'{body}/{method}'
            details[key] = expose(args, body, method, observations, checkpoint, configuration)
            print(key, details[key], flush=True)
    write(completion, details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('offline-root', 'output', 'datasets', 'training', 'aqm-networks'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()

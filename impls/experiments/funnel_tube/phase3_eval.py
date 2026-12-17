"""Select zero-wall configurations and run the frozen 8095 evaluation protocol."""

import argparse
from functools import partial
import os
from pathlib import Path

import numpy as np

from impls.experiments.navigation import iqe_port_eval
from impls.graphs.port_graph import PortGraph
from impls.runtime.artifacts import read, sha, write

from .atlas import working_graph
from .funnel_controller import FunnelController
from .phase1_run import BODIES, graph_summary
from .phase3_sweep import EXTENSIONS, METHODS, SEAM_SETTINGS, ext_key, seam_key


ARMS = {
    'atlas-vanilla': (0., None),
    'atlas-actioncost': (2., None),
    'atlas-funnel': (2., 1.5),
    'atlas-actioncost-lambda5': (5., None),
    'atlas-funnel-offpath2': (2., 2.),
}


def select_body(root, body):
    candidates = []
    for extension in EXTENSIONS:
        ext = ext_key(extension)
        ledgers = {method: read(root / 'sweep' / body / method / ext / 'evaluation.json')
                   for method in METHODS}
        for ratio, k in SEAM_SETTINGS:
            key = seam_key(ratio, k)
            variants = {method: data['variants'][key] for method, data in ledgers.items()}
            if any(row['wall']['leaks'] != 0 or row['wall']['nonfinite'] != 0
                   or row['wall']['pairs'] == 0 for row in variants.values()):
                continue
            tasks, long = ([r['unguarded'][name] for r in variants.values()]
                           for name in ('tasks_reached', 'long_reached'))
            ports, seams = (sum(r['counts'][name] for r in variants.values())
                            for name in ('ports', 'seams'))
            # Prefer reliable full-bank performance across policies, then compression.
            objectives = (tasks.count(5), sum(tasks), long.count(100), sum(long), -ports, -seams)
            candidates.append(dict(ext=ext, seam=key, ext_mult=extension, asym_ratio=ratio,
                                   k_viable=k if ratio > 1 else None, objectives=objectives,
                                   by_policy={m: dict(tasks=tasks[i], long=long[i], counts=r['counts'])
                                              for i, (m, r) in enumerate(variants.items())}))
    if not candidates:
        raise ValueError(f'No common zero-wall configuration for {body}')

    def dominates(a, b):
        return a != b and all(x >= y for x, y in zip(a, b, strict=True))

    frontier = [a for a in candidates if not any(dominates(b['objectives'], a['objectives'])
                                                for b in candidates)]
    return dict(best=max(frontier, key=lambda row: row['objectives']),
                eligible=len(candidates), pareto=frontier)


def prepare(root, config):
    choices = {body: select_body(root, body) for body in BODIES}
    write(root / 'selection.json', choices)
    for body, selection in choices.items():
        best = selection['best']
        for method in METHODS:
            source = root / 'sweep' / body / method / best['ext']
            variant = source / best['seam']
            raw = PortGraph.load(source / 'graph_raw.npz')
            with np.load(source / 'seams.npz', allow_pickle=False) as data:
                certificate = dict(data)
            with np.load(variant / 'audit.npz', allow_pickle=False) as data:
                keep = data['keep']
            for weight in sorted({settings[0] for settings in ARMS.values()}):
                destination = graph_root(root, method, weight) / body
                destination.mkdir(parents=True, exist_ok=True)
                graph = working_graph(raw, keep, certificate, weight)
                graph.save(destination / 'graph.npz')
                graph_summary(destination, graph, dict(lambda_act=weight,
                              wall=read(variant / 'evaluation.json')['wall']))
                for name in ('iqe_features.npy', 'iqe_feature_index.npz', 'inputs.json'):
                    link = destination / name
                    if not link.exists():
                        os.link(source / name, link)
    write(root / 'effective-config.json', read(config))
    write(root / 'closed-loop-parameters.json', dict(
        frozen_config=config, frozen_config_sha256=sha(config),
        arms={arm: dict(lambda_act=weight, offpath_mult=offpath)
              for arm, (weight, offpath) in ARMS.items()},
        r_attach={body: values[2] for body, values in BODIES.items()}, tangent_delta=3))


def graph_root(root, method, weight):
    return root / 'graphs' / f'lambda-{weight:g}' / method


def evaluate(root, arm, body, method, datasets, rollouts, policy_inputs, aqm_networks,
             workers, preflight, *, arms=ARMS):
    weight, offpath = arms[arm]
    output = root / ('preflight' if preflight else 'closed-loop') / arm
    if not preflight and (output / body / method / 'status.json').exists():
        if read(output / body / method / 'status.json')['status'] == 'completed':
            return
        raise ValueError(f'Incomplete prior rollout directory at {output / body / method}')
    argv = ['--config', str(root / 'effective-config.json'), '--body', body, '--method', method,
            '--root', str(output), '--datasets', str(datasets), '--training', str(rollouts),
            '--policy-inputs', str(policy_inputs), '--aqm-networks', str(aqm_networks),
            '--graphs', str(graph_root(root, method, weight)), '--workers', str(workers)]
    if preflight:
        argv.extend(('--preflight', str(preflight)))
    if offpath is None:
        iqe_port_eval.main(argv)
        return
    frozen_factory = iqe_port_eval.PortGraphController
    iqe_port_eval.PortGraphController = partial(FunnelController, r_attach=BODIES[body][2],
                                              offpath_mult=offpath, tangent_delta=3, scc_guard=True)
    try:
        iqe_port_eval.main(argv)
    finally:
        iqe_port_eval.PortGraphController = frozen_factory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--root', type=Path, required=True)
    prep.add_argument('--config', type=Path, required=True)
    run = commands.add_parser('rollout')
    for name in ('root', 'datasets', 'rollouts', 'policy-inputs', 'aqm-networks'):
        run.add_argument('--' + name, type=Path, required=True)
    run.add_argument('--arm', choices=ARMS, required=True)
    run.add_argument('--body', choices=BODIES, required=True)
    run.add_argument('--method', choices=METHODS, required=True)
    run.add_argument('--workers', type=int, required=True)
    run.add_argument('--preflight', type=int)
    settings = vars(parser.parse_args())
    operation = settings.pop('operation')
    (prepare if operation == 'prepare' else evaluate)(**settings)


if __name__ == '__main__':
    main()

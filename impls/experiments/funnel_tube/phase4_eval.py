"""Run 8095-parity Phase 4 evaluation arms."""

import argparse
from itertools import product
from math import isfinite
from pathlib import Path

from impls.runtime.artifacts import read, sha, write

from .phase3_eval import evaluate
from .phase3_sweep import BODIES, METHODS


ARMS = {
    'ergodic-vanilla': (0., None),
    'ergodic-actioncost': (5., None),
    'ergodic-funnel-1.5': (5., 1.5),
    'ergodic-funnel-2.0': (5., 2.),
}


def configured_arms(root):
    parameters = root / 'closed-loop-parameters.json'
    if not parameters.is_file():
        return ARMS
    return {name: (settings['lambda_act'], settings['offpath_mult'])
            for name, settings in read(parameters)['arms'].items()}


def prepare(root, config, frozen_root=None, vanilla_lambda_act=None, funnel_lambda_act=None):
    arms = {}
    for name, offpath, weights in (('vanilla', None, vanilla_lambda_act),
                                   ('funnel-2.0', 2., funnel_lambda_act)):
        for weight in weights or []:
            if not isfinite(weight) or weight < 0:
                raise ValueError('lambda_act must be finite and nonnegative')
            arm = f'ergodic-{name}-lambda-{weight!r}'
            if arm in arms:
                raise ValueError(f'Duplicate sweep arm: {arm}')
            arms[arm] = weight, offpath
    source_root = frozen_root or root
    selected = {}
    for body, method in product(BODIES, METHODS):
        directory = source_root / 'offline' / body / method
        ledger = read(directory / 'completion.json')
        for path, digest in ledger.items():
            assert sha(source_root / path) == digest, path
        source = Path(read(directory / 'selection.json')['selected'])
        selected[f'{body}/{method}'] = read(source / 'evaluation.json')
    write(root / 'offline-readout.json', selected)
    for key, detail in selected.items():
        wall = detail['wall']
        if wall['leaks'] or wall['nonfinite'] or not wall['pairs']:
            raise ValueError(f'{key}: working graph failed the 0.000% seam-crossing check: {wall}')
    write(root / 'effective-config.json', read(config))
    write(root / 'closed-loop-parameters.json', dict(
        frozen_config=config, frozen_config_sha256=sha(config), tangent_delta=3,
        arms={name: dict(lambda_act=weight, offpath_mult=offpath)
              for name, (weight, offpath) in (arms or ARMS).items()},
        r_attach={body: values[2] for body, values in BODIES.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--root', type=Path, required=True)
    prep.add_argument('--config', type=Path, required=True)
    prep.add_argument('--frozen-root', type=Path)
    prep.add_argument('--vanilla-lambda-act', type=float, nargs='+')
    prep.add_argument('--funnel-lambda-act', type=float, nargs='+')
    run = commands.add_parser('rollout')
    for name in ('root', 'datasets', 'rollouts', 'policy-inputs', 'aqm-networks'):
        run.add_argument('--' + name, type=Path, required=True)
    run.add_argument('--arm', required=True)
    run.add_argument('--body', choices=BODIES, required=True)
    run.add_argument('--method', choices=METHODS, required=True)
    run.add_argument('--workers', type=int, required=True)
    run.add_argument('--preflight', type=int)
    settings = vars(parser.parse_args())
    if settings.pop('operation') == 'prepare':
        prepare(**settings)
    else:
        arms = configured_arms(settings['root'])
        if settings['arm'] not in arms:
            run.error(f"unknown arm {settings['arm']!r}. Choose from {', '.join(arms)}")
        evaluate(**settings, arms=arms)


if __name__ == '__main__':
    main()

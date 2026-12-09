"""Select the study type explicitly and load the configuration for its stage."""
import argparse
import json
from pathlib import Path

from impls.runtime.artifacts import read

REPO = Path(__file__).resolve().parents[2]


def study_type(configuration):
    kind = configuration.get('study_kind')
    if kind == 'stitch_baselines':
        return 'train'
    if kind in ('graph_evaluation', 'giant_stitch_exact_g4', 'giant_stitch_scale_extension', 'giant_scale'):
        return 'graph-eval'
    raise ValueError(f'Unsupported study_kind: {kind!r}')


def cli(argv=None):
    parser = argparse.ArgumentParser(prog='ogpc.py study', description=__doc__)
    parser.add_argument('type', choices=('train', 'graph-eval'))
    parser.add_argument('action', choices=('preview', 'prepare', 'preflight', 'execute', 'status', 'report', 'worker'))
    parser.add_argument('--config', type=Path, help='Experiment configuration for preview, prepare or preflight')
    parser.add_argument('--root', type=Path, help='Experiment or registered request directory')
    parser.add_argument('--job', help=argparse.SUPPRESS)
    parser.add_argument('--phase')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--mode', choices=('resume', 'fresh', 'reuse'))
    parser.add_argument('--stop-after-step', type=int)
    args = parser.parse_args(argv)

    new_request = args.action in ('preview', 'prepare', 'preflight')
    if new_request:
        if args.config is None:
            parser.error(f'{args.action} requires --config')
        config_path = args.config
    else:
        if args.root is None or args.config is not None:
            parser.error(f'{args.action} requires --root and reads its registered configuration')
        root = args.root.resolve()
        request = root
        if (root / 'active_request.json').is_file():
            request = Path(read(root / 'active_request.json')['request'])
        config_path = request / 'config.json'
    if not config_path.is_file():
        parser.error(f'Configuration file does not exist: {config_path}')
    config = read(config_path)
    try:
        actual = study_type(config)
    except ValueError as error:
        parser.error(str(error))
    if actual != args.type:
        parser.error(f'{config_path} is a {actual} study, use study {actual} {args.action}')
    if args.phase is not None and args.action != 'execute':
        parser.error('--phase is only valid with execute')
    if (args.job is not None) != (args.action == 'worker'):
        parser.error('worker requires --job')

    overrides = {name: value for name, value in
                 (('seeds', args.seeds), ('mode', args.mode), ('stop_after_step', args.stop_after_step))
                 if value is not None}
    modern = config.get('schema_version') == 2
    allowed = {'seeds'} if args.action != 'prepare' else {'seeds', 'mode', 'stop_after_step'}
    if overrides and (not new_request or not modern or overrides.keys() - allowed):
        parser.error('Use version-two preview/preflight with --seeds or prepare with submission overrides')
    if args.type == 'graph-eval' and overrides.keys() - {'seeds'}:
        parser.error('Graph evaluation accepts only the --seeds submission override')
    if not new_request:
        if not modern:
            from impls.legacy.experiments.stitch_campaign import main
            return main(args.action, request, None, args.job, args.phase)
        if args.type == 'graph-eval':
            from impls.experiments.graph_eval import graph_main
            return graph_main(args.action, request, job=args.job, phase=args.phase)
        from impls.experiments.policy_training.batch import grouped_main
        return grouped_main(args.action, request, job=args.job, phase=args.phase)

    if modern:
        from impls.runtime.configuration import resolve
        config = resolve({**config, **overrides})
    root = Path(args.root or REPO / config['run_root']).resolve()
    if args.action == 'preview':
        if args.type == 'train' and modern:
            from impls.experiments.policy_training.batch import preview_training
            config = preview_training({**config, 'run_root': str(root)})
        elif args.root is not None:
            config['run_root'] = str(root)
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return
    if not modern:
        if args.action != 'prepare':
            parser.error('Historical protocols use prepare, then execute --root ... --phase preflight')
        from impls.legacy.experiments.stitch_campaign import main
        return main('prepare', root, args.config, None, None)
    if args.type == 'graph-eval':
        from impls.experiments.graph_eval import graph_main, register_graph
        request = register_graph(root, config)
        if args.action == 'preflight':
            return graph_main('preflight', request)
        return
    if args.action == 'preflight':
        from impls.experiments.policy_training.audit import run_training_preflight
        return run_training_preflight(config, root)
    from impls.experiments.policy_training.batch import grouped_main
    return grouped_main('prepare', root, config=config)

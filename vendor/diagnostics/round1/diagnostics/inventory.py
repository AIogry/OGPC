"""Verify the supplied campaign lineage and register completed giant models."""
import csv
from collections import defaultdict
from pathlib import Path

from impls.utils.ogpc_sources import local_teacher_source
from .common import read, sha256, write, stamp


def inventory(config, output):
    root = Path(config['baseline_root'])
    records, sources = [], {}
    for campaign_path in sorted(root.glob('navigation_*/campaign.json')):
        campaign = read(campaign_path)
        source = local_teacher_source(campaign['source_dir'], campaign['source']['code_signature'])
        expected = campaign['source']['files']
        for name, digest in expected.items():
            p = (source / name).resolve()
            if not p.is_relative_to(source.resolve()) or not p.is_file() or sha256(p) != digest:
                raise ValueError(f'Frozen source differs: {p}')
        sources[campaign['source_dir']] = {'manifest_sha256': sha256(campaign_path),
            'source_signature': campaign['source']['code_signature'], 'verified_files': len(expected),
            'runtime': campaign['runtime'], 'datasets': campaign['datasets']}
        for run_file in sorted(campaign_path.parent.glob('runs/*/*giant*/seed_*/attempt_*/run.json')):
            run = read(run_file)
            artifact = run_file.parent / 'artifacts'
            flags = read(artifact / 'flags.json')
            method, env, seed = flags['agent']['agent_name'], flags['env_name'], int(flags['seed'])
            with (artifact / 'eval.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            late = [float(r['evaluation/overall_success']) for r in rows
                    if int(float(r['step'])) in (800000,900000,1000000)]
            cp = artifact / 'params_1000000.pkl'
            row = {'id': f'{method}__{env}__s{seed}', 'method': method, 'env': env, 'seed': seed,
                   'status': run.get('status'), 'source': campaign['source_dir'], 'campaign': str(campaign_path.parent),
                   'artifacts': str(artifact), 'checkpoint': str(cp), 'checkpoint_exists': cp.is_file(),
                   'late_mean': sum(late) / len(late) if late else None,
                   'final_success': float(rows[-1]['evaluation/overall_success']),
                   'task_final': {k:float(v) for k,v in rows[-1].items() if k.startswith('evaluation/task') and k.endswith('_success')},
                   'selected': method in config['methods_by_env'].get(env, [])}
            if row['selected']:
                if row['status'] != 'completed' or not cp.is_file():
                    raise ValueError(f'Selected run is not complete: {row}')
                sidecar = read(cp.with_name('checkpoint_1000000.json'))
                row['checkpoint_sha256'] = sha256(cp)
                if row['checkpoint_sha256'] != sidecar['sha256']:
                    raise ValueError(f'Checkpoint digest differs: {cp}')
                row['flags_sha256'] = sha256(artifact / 'flags.json')
                row['source_signature'] = sources[campaign['source_dir']]['source_signature']
            records.append(row)
    selected = [r for r in records if r['selected']]
    expected_count = sum(len(v) for v in config['methods_by_env'].values()) * len(config['training_seeds'])
    if len(selected) != expected_count or len({r['id'] for r in selected}) != expected_count:
        raise ValueError('Selected completed checkpoint matrix is incomplete.')
    write(Path(output) / 'inventory.json', {'created_at':stamp(),'all_giant_runs':records,'selected':selected,
          'source_verification':sources,'selection_rationale':config['selection_rationale']})
    write(Path(output) / 'config.json', config)
    return selected

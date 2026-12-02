"""Recompute the offline dynamics study's identities and selected test errors."""
import argparse
from pathlib import Path
import pickle
import shutil
import sys
import numpy as np


def audit(root):
    root = Path(root).resolve()
    sys.path.insert(0, str(root / 'source'))
    from impls.runtime.artifacts import read, sha, stamp, write
    from impls.legacy.utils.dynamics_model import episode_layout, fit_normalization, fixed_windows, model_functions
    from impls.legacy.evaluation.dynamics_prediction import evaluate_windows
    cfg, protocol = read(root / 'config.json'), read(root / 'protocol.json')
    for p, key in [('config.json','config_sha256'), ('plan.md','plan_sha256'),
                   ('source_manifest.json','source_manifest_sha256'), ('maze_diagnostic.json','maze_diagnostic_sha256')]:
        if sha(root / p) != protocol[key]: raise ValueError(f'Registered {p} differs')
    for path, digest in read(root / 'source_manifest.json').items():
        if sha(root / 'source' / path) != digest: raise ValueError(f'Frozen source differs: {path}')
    if sha(cfg['raw_data']) != cfg['raw_sha256']: raise ValueError('Raw input changed')
    if sha(root / 'inputs.npz') != read(root / 'inputs_audit.json')['inputs_sha256']:
        raise ValueError('Prepared input identity changed')
    with np.load(cfg['raw_data'], allow_pickle=False) as z:
        obs, actions, terminals = z['observations'].astype(np.float32), z['actions'].astype(np.float32), z['terminals'].astype(bool)
    with np.load(root / 'inputs.npz', allow_pickle=False) as z: split = {k: z[k] for k in z.files}
    starts, ends, episode = episode_layout(terminals)
    if not np.array_equal(starts, split['starts']) or not np.array_equal(ends, split['ends']):
        raise ValueError('Episode layout does not match')
    expected = np.random.default_rng(cfg['split_seed']).permutation(500)
    for key, group in [('train', expected[:400]), ('validation', expected[400:450]), ('test', expected[450:])]:
        if not np.array_equal(split[key+'_episodes'], group): raise ValueError('Split differs: '+key)
        windows = fixed_windows(starts, ends, group, cfg['windows_per_episode'], cfg['window_seed_'+key], horizon=10)
        if not np.array_equal(split[key+'_windows'], windows): raise ValueError('Windows differ: '+key)
        if np.any(episode[windows] != episode[windows+10]): raise ValueError('Window crosses episode')
    fit = np.flatnonzero(np.isin(episode, split['train_episodes']) & ~terminals)
    if not np.array_equal(fit, split['fit_indices']) or np.any(episode[fit] != episode[fit+1]):
        raise ValueError('Fit transition identity/boundary differs')
    norm = fit_normalization(obs, actions, fit)
    for key, val in norm.items():
        if not np.array_equal(val, split[key]): raise ValueError('Fit-only normalization differs: '+key)
    history, selection = read(root / 'history.json'), read(root / 'selection.json')
    if sha(root/'history.json') != selection['history_sha256']: raise ValueError('History changed')
    if [r['step'] for r in history] != list(range(cfg['check_every'], selection['last_step']+1, cfg['check_every'])):
        raise ValueError('History steps are incomplete')
    best = min(history, key=lambda r: (r['validation']['1']['normalized_mse'], r['step']))
    if best['step'] != selection['selected_step']: raise ValueError('Checkpoint selection differs')
    meaningful, stale, first_stop = float('inf'), 0, None
    for row in history:
        v = row['validation']['1']['normalized_mse']
        if v <= meaningful * (1-cfg['relative_improvement']): meaningful, stale = v, 0
        else: stale += 1
        if row['step'] >= cfg['minimum_updates'] and stale >= cfg['patience_checks'] and first_stop is None:
            first_stop = row['step']
        cp = root / 'checkpoints' / f"step_{row['step']:06d}.pkl"
        if sha(cp) != row['checkpoint_sha256']: raise ValueError('Checkpoint hash differs')
        with cp.open('rb') as f: item = pickle.load(f)
        if item['step'] != row['step'] or int(item['optimizer_state'][0].count) != row['step']:
            raise ValueError('Optimizer count and registered step differ')
        if item['inputs_sha256'] != sha(root/'inputs.npz') or item['protocol_sha256'] != sha(root/'protocol.json'):
            raise ValueError('Checkpoint inputs/protocol mismatch')
    if selection['stop_reason'] == 'validation_plateau' and first_stop != selection['last_step']:
        raise ValueError('Stop rule differs')
    if sha(root/selection['selected_checkpoint']) != selection['selected_sha256']:
        raise ValueError('Selected model digest differs')
    with (root/selection['selected_checkpoint']).open('rb') as f: payload = pickle.load(f)
    _, _, _, rollout = model_functions(norm, cfg['model_seed'] % (2**32), cfg['hidden_dims'], cfg['learning_rate'])
    cpu, detail = evaluate_windows(payload['params'], rollout, obs, actions, split['test_windows'], norm)
    stored = read(root/'analysis/test_metrics.json')
    with np.load(root/'analysis/test_window_errors.npz', allow_pickle=False) as z:
        saved = {k:z[k] for k in z.files}
    if sha(root/'analysis/test_window_errors.npz') != stored['errors_sha256']:
        raise ValueError('Per-window test ledger changed')
    if not np.array_equal(saved['indices'], split['test_windows']): raise ValueError('Test windows differ')
    comparisons = {}
    for h in (1,5,10):
        key = 'xy_error_'+str(h)
        saved_mean = float(np.mean(saved[key]))
        reported = stored['metrics'][str(h)]['xy_error_m']['mean']
        if abs(saved_mean-reported)>1e-6: raise ValueError('Test ledger/summary mismatch')
        diff = np.abs(detail[key]-saved[key])
        comparisons[str(h)] = {'saved_mean_m': saved_mean, 'cpu_mean_m': float(np.mean(detail[key])),
                               'max_window_abs_difference_m': float(diff.max()), 'mean_abs_difference_m': float(diff.mean())}
        if abs(cpu[str(h)]['xy_error_m']['mean']-reported) > .002 or diff.max() > .05:
            raise ValueError('CPU replay differs materially from recorded GPU test predictions')
    out = {'passed': True, 'at': stamp(), 'scope': 'independent CPU read-back and recomputation of selected frozen offline model; no simulator',
           'raw_sha256': cfg['raw_sha256'], 'episode_split': [400,50,50], 'fit_transitions': len(fit),
           'test_windows': len(split['test_windows']), 'checkpoints_verified': len(history),
           'selected_step': selection['selected_step'], 'optimizer_counts_verified': True,
           'stop_rule_first_trigger': first_stop, 'fit_only_normalization_verified': True,
           'cpu_gpu_xy_replay': comparisons, 'audit_source_sha256': sha(Path(__file__))}
    shutil.copy2(Path(__file__), root/'analysis/audit_source.py')
    write(root/'analysis/integrity.json', out)
    print(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    audit(args.root)

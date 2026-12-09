"""One registered offline locomotion dynamics model; no policy or simulator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np
from impls.runtime.artifacts import read, sha, stamp, write
from impls.legacy.utils.dynamics_model import (align_next_quaternion, early_stop_step, episode_layout,
                                        fit_normalization, fixed_windows, model_functions)
from impls.legacy.evaluation.dynamics_prediction import (diagnostic_strata, episode_bootstrap,
                                                   evaluate_windows, plot_history)

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / 'configs/legacy/dynamics_prediction/ant_dynamics_prediction.json'
SOURCES = ['scripts/ogpc.py', 'impls/experiments/__init__.py', 'impls/legacy/experiments/dynamics_prediction.py',
           'impls/evaluation/__init__.py', 'impls/legacy/evaluation/dynamics_prediction.py',
           'impls/utils/__init__.py', 'impls/legacy/utils/dynamics_model.py', 'impls/runtime/artifacts.py',
           'impls/legacy/utils/supervision_decomposition.py', 'impls/networks/__init__.py',
           'impls/legacy/networks/baseline_planner.py']


def register(root, config_path):
    cfg = read(config_path)
    data = Path(cfg['raw_data'])
    if sha(data) != cfg['raw_sha256']:
        raise ValueError('Raw input hash does not match the registered dataset')
    plan = REPO / cfg['plan']
    maze_source = REPO / cfg['maze_source']
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    working = subprocess.check_output(['git', 'status', '--short'], cwd=REPO, text=True)
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(plan, root / 'plan.md')
    shutil.copy2(config_path, root / 'config.json')
    maze = read(maze_source)
    write(root / 'maze_diagnostic.json', {'maze': maze['maze'], 'unit': maze['maze_unit'],
                                          'source': str(maze_source), 'source_sha256': sha(maze_source),
                                          'scope': 'diagnostic stratification only; never model input'})
    manifest = {}
    for rel in SOURCES:
        out = root / 'source' / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, out)
        manifest[rel] = sha(out)
    write(root / 'source_manifest.json', manifest)
    (root / 'source_git_status.txt').write_text(working)
    write(root / 'protocol.json', {'registered_at': stamp(), 'source_commit': revision,
          'plan_sha256': sha(root / 'plan.md'), 'config_sha256': sha(root / 'config.json'),
          'source_manifest_sha256': sha(root / 'source_manifest.json'),
          'maze_diagnostic_sha256': sha(root / 'maze_diagnostic.json'),
          'raw_path': str(data), 'raw_bytes': data.stat().st_size, 'raw_sha256': sha(data),
          'scope': cfg['scope'], 'test_access': 'once after validation checkpoint selection'})
    write(root / 'status.json', {'status': 'registered', 'at': stamp()})
    print(f'Registered offline prediction run at {root}', flush=True)


def verify(root):
    protocol = read(root / 'protocol.json')
    for name, key in [('plan.md', 'plan_sha256'), ('config.json', 'config_sha256'),
                      ('source_manifest.json', 'source_manifest_sha256'),
                      ('maze_diagnostic.json', 'maze_diagnostic_sha256')]:
        if sha(root / name) != protocol[key]:
            raise ValueError(f'Registered file changed: {name}')
    manifest = read(root / 'source_manifest.json')
    for rel, digest in manifest.items():
        if sha(root / 'source' / rel) != digest:
            raise ValueError(f'Frozen source changed: {rel}')
    if sha(protocol['raw_path']) != protocol['raw_sha256']:
        raise ValueError('Raw input changed')
    return read(root / 'config.json')


def load_raw(cfg):
    with np.load(cfg['raw_data'], allow_pickle=False) as z:
        obs, actions, terminals = z['observations'], z['actions'], z['terminals'].astype(bool)
    if obs.ndim != 2 or obs.shape[1] != 29 or actions.shape != (len(obs), 8) or len(terminals) != len(obs):
        raise ValueError('Unexpected Ant state/action shape')
    return obs.astype(np.float32), actions.astype(np.float32), terminals


def prepare(root):
    cfg = verify(root)
    if (root / 'inputs.npz').exists():
        raise FileExistsError('Preparation already exists')
    obs, actions, terminals = load_raw(cfg)
    starts, ends, episode = episode_layout(terminals)
    if len(ends) != 500 or not np.isfinite(obs).all() or not np.isfinite(actions).all():
        raise ValueError('Unexpected episodes or nonfinite input')
    if actions.min() < -1.000001 or actions.max() > 1.000001:
        raise ValueError('Recorded actions exceed expected bounds')
    with np.load(cfg['raw_data'], allow_pickle=False) as z:
        if not np.array_equal(obs[:, :15], z['qpos']) or not np.array_equal(obs[:, 15:], z['qvel']):
            raise ValueError('Observed Ant states do not reproduce qpos and qvel')
    qnorm = np.linalg.norm(obs[:, 3:7], axis=1)
    if not np.allclose(qnorm, 1., rtol=1e-5, atol=1e-5):
        raise ValueError('Input quaternion norms outside tolerance')
    rng = np.random.default_rng(cfg['split_seed'])
    ids = rng.permutation(500)
    train, validation, test = ids[:400], ids[400:450], ids[450:]
    fit = np.flatnonzero(np.isin(episode, train) & ~terminals)
    if np.any(episode[fit] != episode[fit + 1]):
        raise ValueError('Training transition crosses episode boundary')
    norm = fit_normalization(obs, actions, fit)
    windows = {name + '_windows': fixed_windows(starts, ends, group, cfg['windows_per_episode'],
                 cfg['window_seed_' + name], horizon=10)
               for name, group in [('train', train), ('validation', validation), ('test', test)]}
    for name, block in windows.items():
        if np.any(episode[block] != episode[block + 10]) or np.any(episode[block] != episode[block - 1]):
            raise ValueError(f'{name} contains cross-episode windows')
    np.savez_compressed(root / 'inputs.npz', train_episodes=train, validation_episodes=validation,
        test_episodes=test, starts=starts, ends=ends, fit_indices=fit, **windows, **norm)
    write(root / 'inputs_audit.json', {'at': stamp(), 'shape': list(obs.shape), 'action_shape': list(actions.shape),
          'episodes': 500, 'split_episodes': [400, 50, 50], 'fit_transitions': len(fit),
          'windows': {n: len(x) for n, x in windows.items()}, 'action_min': float(actions.min()),
          'action_max': float(actions.max()), 'quaternion_norm_min': float(qnorm.min()),
          'quaternion_norm_max': float(qnorm.max()), 'data_hash': cfg['raw_sha256'],
          'inputs_sha256': sha(root / 'inputs.npz'), 'valid_episode_boundaries': True})
    write(root / 'status.json', {'status': 'prepared', 'at': stamp(), 'inputs_sha256': sha(root / 'inputs.npz')})
    print(json.dumps(read(root / 'inputs_audit.json'), ensure_ascii=False), flush=True)


def load_inputs(root):
    cfg = verify(root)
    if sha(root / 'inputs.npz') != read(root / 'inputs_audit.json')['inputs_sha256']:
        raise ValueError('Prepared split changed')
    with np.load(root / 'inputs.npz', allow_pickle=False) as z:
        split = {k: z[k] for k in z.files}
    obs, actions, terminals = load_raw(cfg)
    return cfg, split, obs, actions, terminals


def train(root):
    import jax
    import jax.numpy as jnp
    import flax
    import optax
    from flax.serialization import to_bytes
    cfg, split, obs, actions, _ = load_inputs(root)
    if (root / 'history.json').exists() or (root / 'checkpoints').exists():
        raise FileExistsError('Training has already begun; preserve its attempt')
    (root / 'checkpoints').mkdir()
    norm = {k: split[k] for k in ('input_mean', 'input_scale', 'delta_mean', 'delta_scale')}
    ids = split['fit_indices']
    s = obs[ids]
    y = align_next_quaternion(s, obs[ids + 1]) - s
    x = np.concatenate([s, actions[ids]], axis=1)
    x = ((x - norm['input_mean']) / norm['input_scale']).astype(np.float32)
    y = ((y - norm['delta_mean']) / norm['delta_scale']).astype(np.float32)
    xdev, ydev = jnp.asarray(x), jnp.asarray(y)
    del x, y, s
    effective_model_seed = cfg['model_seed'] % (2**32)
    effective_sample_seed = cfg['sampler_seed'] % (2**32)
    state, update, predict, rollout = model_functions(norm, effective_model_seed, cfg['hidden_dims'], cfg['learning_rate'])
    key = jax.random.PRNGKey(effective_sample_seed)
    count = len(ids)

    @jax.jit
    def block(current, rng, features, targets):
        def body(_, carry):
            current, rng = carry
            rng, subkey = jax.random.split(rng)
            ix = jax.random.randint(subkey, (cfg['batch_size'],), 0, count)
            current, _ = update(current, features[ix], targets[ix])
            return current, rng
        return jax.lax.fori_loop(0, cfg['check_every'], body, (current, rng))

    devices = [str(x) for x in jax.devices()]
    write(root / 'runtime.json', {'started_at': stamp(), 'python': sys.executable, 'python_version': sys.version,
        'jax_version': jax.__version__, 'flax_version': flax.__version__, 'optax_version': optax.__version__,
        'numpy_version': np.__version__, 'backend': jax.default_backend(), 'devices': devices,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'model_seed': cfg['model_seed'], 'effective_uint32_model_seed': effective_model_seed,
        'sampler_seed': cfg['sampler_seed'], 'effective_uint32_sampler_seed': effective_sample_seed,
        'parameter_count': sum(v.size for v in jax.tree_util.tree_leaves(state.params)),
        'initial_parameter_sha256': hashlib.sha256(to_bytes(state.params)).hexdigest(),
        'optimizer': 'Adam', 'minibatch_sampling': 'uniform recorded training transitions with replacement'})
    hist = []
    started = time.monotonic()
    for step in range(cfg['check_every'], cfg['max_updates'] + 1, cfg['check_every']):
        state, key = block(state, key, xdev, ydev)
        jax.block_until_ready(state.step)
        train_metrics, _ = evaluate_windows(state.params, rollout, obs, actions, split['train_windows'], norm)
        val_metrics, _ = evaluate_windows(state.params, rollout, obs, actions, split['validation_windows'], norm)
        row = {'step': step, 'train': train_metrics, 'validation': val_metrics,
               'elapsed_seconds': time.monotonic() - started}
        hist.append(row)
        cp = root / 'checkpoints' / f'step_{step:06d}.pkl'
        with cp.open('xb') as f:
            pickle.dump({'step': step, 'params': jax.device_get(state.params),
                         'optimizer_state': jax.device_get(state.opt_state),
                         'rng': np.asarray(key), 'normalization': norm,
                         'inputs_sha256': sha(root / 'inputs.npz'),
                         'protocol_sha256': sha(root / 'protocol.json')}, f, protocol=pickle.HIGHEST_PROTOCOL)
        row['checkpoint_sha256'] = sha(cp)
        write(root / 'history.json', hist)
        best = min(hist, key=lambda x: (x['validation']['1']['normalized_mse'], x['step']))
        stop = early_stop_step(hist, cfg['minimum_updates'], cfg['patience_checks'], cfg['relative_improvement'])
        write(root / 'status.json', {'status': 'training', 'at': stamp(), 'pid': os.getpid(),
             'step': step, 'best_step': best['step'], 'validation_mse': val_metrics['1']['normalized_mse'],
             'training_mse': train_metrics['1']['normalized_mse'], 'stop_triggered': bool(stop)})
        print(json.dumps({'step': step, 'train_mse': train_metrics['1']['normalized_mse'],
                          'val_mse': val_metrics['1']['normalized_mse'], 'best_step': best['step'],
                          'val_xy_10m': val_metrics['10']['xy_error_m']['mean'],
                          'seconds': round(time.monotonic()-started, 1)}, ensure_ascii=False), flush=True)
        if stop:
            break
    best = min(hist, key=lambda x: (x['validation']['1']['normalized_mse'], x['step']))
    write(root / 'selection.json', {'selected_step': best['step'], 'selected_checkpoint': f'checkpoints/step_{best["step"]:06d}.pkl',
          'selected_sha256': best['checkpoint_sha256'], 'last_step': hist[-1]['step'],
          'stop_reason': 'validation_plateau' if stop else 'maximum_updates',
          'selection_metric': 'validation recorded-action one-step normalized state MSE',
          'test_used_for_selection': False, 'history_sha256': sha(root / 'history.json')})
    plot_history(hist, root / 'analysis' / 'training_curves.png')
    write(root / 'status.json', {'status': 'trained', 'at': stamp(), **read(root / 'selection.json')})
    print('Model checkpoint selected; independent test remains.', flush=True)


def test_and_report(root):
    import jax
    cfg, split, obs, actions, terminals = load_inputs(root)
    result_file = root / 'analysis' / 'test_metrics.json'
    if result_file.exists():
        raise FileExistsError('Independent test already evaluated; preserve results')
    selection = read(root / 'selection.json')
    if sha(root / selection['selected_checkpoint']) != selection['selected_sha256']:
        raise ValueError('Selected checkpoint identity changed')
    if sha(root / 'history.json') != selection['history_sha256']:
        raise ValueError('Training history changed')
    with (root / selection['selected_checkpoint']).open('rb') as f:
        payload = pickle.load(f)
    if payload['step'] != selection['selected_step'] or payload['inputs_sha256'] != sha(root / 'inputs.npz'):
        raise ValueError('Selected checkpoint identity invalid')
    norm = {k: split[k] for k in ('input_mean', 'input_scale', 'delta_mean', 'delta_scale')}
    _, _, _, rollout = model_functions(norm, cfg['model_seed'] % (2**32), cfg['hidden_dims'], cfg['learning_rate'])
    indices = split['test_windows']
    masks, strata_info = diagnostic_strata(indices, obs, split['fit_indices'], read(root / 'maze_diagnostic.json')['maze'])
    metrics, detail = evaluate_windows(payload['params'], rollout, obs, actions, indices, norm, metadata=masks)
    _, _, episode = episode_layout(terminals)
    bootstrap = episode_bootstrap(indices, episode, detail)
    result_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / 'analysis/test_window_errors.npz', indices=indices, episode=episode[indices],
                        **detail, **{'stratum_' + k: v for k, v in masks.items()})
    report = {'at': stamp(), 'selected_step': selection['selected_step'], 'model_sha256': selection['selected_sha256'],
              'test_episodes': len(split['test_episodes']), 'test_windows': len(indices), 'metrics': metrics,
              'episode_bootstrap': bootstrap, 'strata_definitions': strata_info,
              'scope': 'Recorded-action free rollout on held-out episodes, not policy, counterfactual or closed-loop evaluation',
              'errors_sha256': sha(root / 'analysis/test_window_errors.npz'), 'backend': jax.default_backend()}
    write(result_file, report)
    history = read(root / 'history.json')
    best = next(x for x in history if x['step'] == selection['selected_step'])
    last = history[-1]
    overfit = (last['validation']['1']['normalized_mse'] > best['validation']['1']['normalized_mse'] * 1.01
               and last['train']['1']['normalized_mse'] < best['train']['1']['normalized_mse'])
    m1, m5, m10 = (metrics[str(h)] for h in (1, 5, 10))
    lines = [
        '# Ant 单模型离线动力学预测', '',
        '只训练一个动作条件 MLP；无 policy/value 更新，无动作排序，无模拟器控制回合。', '',
        f"- 数据：Giant-Navigate 500 条 episode；训练/验证/测试为 400/50/50，训练转移 {len(split['fit_indices']):,} 条。",
        f"- 模型：29 维观测＋8 维动作输入、29 维残差输出，三层 256；训练至 {selection['last_step']:,} 步，选择验证一步误差最小的 {selection['selected_step']:,} 步。",
        f"- 停止原因：{selection['stop_reason']}；后者若为最大预算，仍须检查曲线，不能声称充分收敛。",
        f"- 验证一步归一化 MSE：所选 {best['validation']['1']['normalized_mse']:.6f}，末次 {last['validation']['1']['normalized_mse']:.6f}；同期训练误差为 {best['train']['1']['normalized_mse']:.6f} → {last['train']['1']['normalized_mse']:.6f}。",
        f"- 训练下降且验证较最佳上升超过 1% 的过拟合迹象：{'有' if overfit else '未观察到（不等于没有过拟合或分布外误差）'}。", '',
        '| 预测步数 | 模型 XY 平均误差（米） | 保持位置误差（米） | 恒速外推误差（米） | 姿态角平均误差（度） | 速度 L2 平均误差 |',
        '|---:|---:|---:|---:|---:|---:|']
    for h in (1, 5, 10):
        m = metrics[str(h)]
        lines.append(f"| {h} | {m['xy_error_m']['mean']:.5f} | {m['baseline_xy_keep_m']['mean']:.5f} | {m['baseline_xy_constant_displacement_m']['mean']:.5f} | {m['orientation_error_deg']['mean']:.3f} | {m['velocity_l2']['mean']:.4f} |")
    lines += ['', f"独立测试为 {len(split['test_episodes'])} 条 episode、{len(indices)} 个固定窗口；真实记录动作序列驱动模型自由展开，未使用 policy 反事实动作。",
        '测试均值和分位、按整条 episode 抽样区间、墙体/速度/位置支持分层均在 `analysis/test_metrics.json`。',
        '推断范围仅为固定地图、数据来源与记录动作；新动作、策略访问状态、接缝和闭环收益未测。', '',
        '![训练与验证曲线](analysis/training_curves.png)', '',
        '[训练曲线账本](history.json) · [模型选择](selection.json) · [测试统计](analysis/test_metrics.json) · [测试逐窗口误差](analysis/test_window_errors.npz) · [数据身份](inputs_audit.json) · [冻结协议](protocol.json)']
    (root / 'FINDINGS.md').write_text('\n'.join(lines) + '\n')
    write(root / 'status.json', {'status': 'completed', 'at': stamp(), 'report': 'FINDINGS.md',
                                 'selected_step': selection['selected_step'], 'test_sha256': sha(result_file)})
    print((root / 'FINDINGS.md').read_text(), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['register', 'prepare', 'train', 'test', 'status'])
    parser.add_argument('--root', type=Path)
    parser.add_argument('--config', type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    cfg = read(args.config) if args.stage == 'register' or args.root is None else None
    root = (args.root or REPO / cfg['run_root']).resolve()
    try:
        if args.stage == 'register': register(root, args.config)
        elif args.stage == 'prepare': prepare(root)
        elif args.stage == 'train': train(root)
        elif args.stage == 'test': test_and_report(root)
        else: print((root / 'status.json').read_text(), end='')
    except Exception as error:
        if root.exists() and args.stage not in ('register', 'status'):
            write(root / 'failure.json', {'at': stamp(), 'stage': args.stage, 'type': type(error).__name__, 'error': str(error)})
        raise


if __name__ == '__main__':
    main()

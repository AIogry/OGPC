#!/usr/bin/env python3
"""Evaluate synchronized equal-update HRM/MLP checkpoints, without learning.

The full navigation tests use the newly trained low controller.  The separate
MQE ranking test intentionally uses the original 100k low controller and its
already measured outcomes.  These two experiments must never be conflated.
"""
import argparse
import copy
import gc
import hashlib
import html
import json
import os
from pathlib import Path, PurePosixPath
import pickle
import sys
import zipfile

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'impls'), str(ROOT)]
import flax.serialization
import jax
import numpy as np

from impls.legacy.experiments.evaluate import CONDITIONS as FULL_CONDITIONS
from impls.legacy.experiments.common import stamp, write, phase
from impls.legacy.utils.goal_checkpoints import MODEL_KEYS, _verify_tree
from impls.legacy.experiments import settings as settings
from impls.legacy.experiments.common import snapshot, extract_snapshot
from impls.legacy.utils.trajectory_data import sha256
from impls.legacy.utils.source_layout import verify_files
from impls.legacy.evaluation.goal_planning import FrozenPolicy, make_env, rollout_batch
from impls.legacy.utils.goal_spec import GoalSpec, StateTransform, errors, reached
from impls.legacy.agents.goal_planning import create_models
from impls.legacy.networks.goal_planning import create_mlp

TARGET_STEP = settings.CONFIG['comparison']['target_steps']
OLD = settings.run('base_evaluation')
PERIODIC = settings.run('replanning')
VALUE_STUDY = settings.run('value_validation')
MAIN_CONDITIONS = [dict(name='K1', mode='planning', k=1, scorer=0, eta=2., period=25)]
MAIN_CONDITIONS += [dict(name=f'K{k}_Q{q}', mode='planning', k=k, scorer=q,
                         eta=2., period=25) for k in (4, 8) for q in range(3)]
EXTRA_CONDITIONS = [dict(name=f'K4_Q1_C{c}', mode='planning', k=4, scorer=1,
                          eta=2., period=c) for c in (10, 50, 100)]
EXTRA_CONDITIONS += [dict(name='K4_signed_C25', mode='planning', k=4, scorer=2,
                          eta=2., period=25, g2_form='signed_power')]


def verify_source(campaign, current_root=ROOT):
    campaign = Path(campaign)
    protocol = json.loads((campaign / 'protocol.json').read_text())
    archive = campaign / 'source.zip'
    if sha256(archive) != protocol['source_archive_sha256']:
        raise ValueError('Comparison source archive SHA256 mismatch.')
    expected = protocol['source_files']
    required = {'impls/legacy/agents/goal_planning.py', 'impls/legacy/networks/goal_planning.py',
                'impls/legacy/utils/trajectory_data.py', 'impls/legacy/utils/goal_spec.py',
                'impls/legacy/evaluation/goal_planning.py', 'impls/legacy/networks/goal_planning.py',
                'impls/legacy/experiments/evaluate_comparison.py'}
    legacy = {'impls/round1/learning.py', 'impls/round1/models.py',
              'impls/round1/data.py', 'impls/round1/goals.py',
              'impls/round1/evaluation.py', 'impls/round1_million/mlp.py',
              'scripts/evaluate_round1_million.py'}
    if not required.issubset(expected) and not legacy.issubset(expected):
        raise ValueError('Comparison source manifest is incomplete.')
    with zipfile.ZipFile(archive) as z:
        for name, digest in expected.items():
            p = PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts:
                raise ValueError('Unsafe source manifest path.')
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError(f'Archived source mismatch: {name}')
    verify_files(current_root, expected)
    return protocol


def validate_payload(saved, sidecar):
    if saved.get('step') != TARGET_STEP or sidecar.get('step') != TARGET_STEP:
        raise ValueError(f'Evaluation requires exactly {TARGET_STEP} updates.')
    if saved.get('config', {}).get('steps') != TARGET_STEP:
        raise ValueError(f'Evaluation checkpoint target must be {TARGET_STEP}.')
    counters = {name: TARGET_STEP for name in ('low', 'mqe', 'proposal', 'mlp')}
    if saved.get('module_steps') != counters or sidecar.get('module_steps') != counters:
        raise ValueError(f'All four modules must have {TARGET_STEP} completed updates.')
    if set(saved.get('models', {})) != MODEL_KEYS or 'mlp' not in saved:
        raise ValueError('Complete HRM/low/MQE and independent MLP states required.')


class ComparisonPolicy(FrozenPolicy):
    """Validated new checkpoint with the original FrozenPolicy inference API."""

    def __init__(self, checkpoint, campaign, batch_size=32):
        self.checkpoint = Path(checkpoint).resolve()
        protocol = verify_source(campaign)
        sidecar = json.loads(self.checkpoint.with_suffix('.json').read_text())
        payload = self.checkpoint.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != sidecar.get('sha256'):
            raise ValueError('Comparison checkpoint SHA256 mismatch.')
        saved = pickle.loads(payload)  # Only trusted local training artifacts.
        validate_payload(saved, sidecar)
        if saved.get('source_archive_sha256') != protocol['source_archive_sha256']:
            raise ValueError('Checkpoint and registered source archive differ.')
        self.config = saved['config']
        templates = create_models(self.config, self.config['seed'])
        templates['mlp'] = create_mlp(self.config, self.config['seed'])
        self.all_states = {}
        for name, template in templates.items():
            raw = saved['mlp'] if name == 'mlp' else saved['models'][name]
            state = flax.serialization.from_state_dict(template, raw)
            _verify_tree(template, state, name)
            if int(state.step) != TARGET_STEP + 1:
                raise ValueError(f'Invalid comparison model counter: {name}')
            if any(not np.isfinite(np.asarray(v)).all() for v in
                   jax.tree_util.tree_leaves(flax.serialization.to_state_dict(state))):
                raise ValueError(f'Nonfinite checkpoint state: {name}')
            self.all_states[name] = state
        self.states = {name: self.all_states[name] for name in MODEL_KEYS}
        self.transform = StateTransform.from_dict(self.config['normalization'])
        self.spec = GoalSpec(**self.config['goal_spec'])
        self.seed = int(self.config['seed'])
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError('Inference batch size must be positive.')
        self.architecture = 'hrm'
        self.provenance = {'checkpoint': str(self.checkpoint), 'sha256': digest,
                           'step': TARGET_STEP, 'module_steps': saved['module_steps'],
                           'source_archive_sha256': protocol['source_archive_sha256']}
        self._action_fn = jax.jit(lambda s, u: self.states['low'](s, u, method='policy'))
        self._proposal_fns, self._value_fns = {}, {}

    def with_architecture(self, architecture):
        if architecture not in ('hrm', 'mlp'):
            raise ValueError('Architecture must be hrm or mlp.')
        result = copy.copy(self)
        result.architecture = architecture
        result.states = dict(self.states)
        result.states['proposal'] = self.all_states['proposal' if architecture == 'hrm' else 'mlp']
        result._proposal_fns = {}
        # Identical low/MQE objects and compiled functions, independent proposal.
        result._value_fns = self._value_fns
        return result


def verify_trace(records, packed, tasks, success_mode):
    """Check actual simulator histories, rather than trusting summary flags."""
    obs, act = packed['observations'], packed['actions']
    if not np.isfinite(obs).all() or not np.isfinite(act).all() or np.any(np.abs(act) > 1):
        raise ValueError('Nonfinite trace or out-of-range action.')
    oo, ao = packed['observation_offsets'], packed['action_offsets']
    if len(records) != len(tasks) or len(oo) != len(tasks) + 1 or len(ao) != len(oo):
        raise ValueError('Trace task count mismatch.')
    for i, (row, task) in enumerate(zip(records, tasks)):
        trajectory = obs[oo[i]:oo[i + 1]]
        steps = int(ao[i + 1] - ao[i])
        np.testing.assert_allclose(trajectory[0], task['initial'], rtol=0, atol=1e-6)
        if len(trajectory) != steps + 1 or row['steps'] != steps or steps > 2000:
            raise ValueError('Trace step budget mismatch.')
        target = np.asarray(task['goal'])
        hits = reached(trajectory, target) if success_mode == 'full' else np.linalg.norm(trajectory[:, :2] - target[:2], axis=1) <= .5
        first = np.flatnonzero(hits)
        if bool(len(first)) != bool(row['success']):
            raise ValueError('Trace success mismatch.')
        if len(first) and (int(first[0]) != steps or row.get('first_success_step') != steps):
            raise ValueError('Rollout did not stop on its first goal hit.')
        period = row.get('replan_interval')
        limit = min(100, period) if period else 100
        if any(d.get('local_steps', 0) > limit for d in row['decisions']):
            raise ValueError('Local command exceeded its replan/timeout budget.')
        if row['generated_candidates'] != row['proposal_calls'] * row['condition'].get('k', 1):
            raise ValueError('Candidate retry/refill detected.')
    return {'rollouts_checked': len(records), 'actions_checked': len(act),
            'first_hit_and_budget_checked': True}


def pack_into(archive, prefix, arrays):
    """Append one condition to a single NPZ without retaining previous traces."""
    for key, array in arrays.items():
        with archive.open(prefix + '__' + key + '.npy', 'w', force_zip64=True) as out:
            np.lib.format.write_array(out, np.asarray(array), allow_pickle=False)


def proposal_diagnosis(policies, output):
    from impls.legacy.experiments.replanning import geometry
    protocol = json.loads((PERIODIC / 'protocol.json').read_text())
    path = PERIODIC / 'diagnostic_banks.npz'
    if sha256(path) != protocol['bank_sha256']:
        raise ValueError('Existing proposal diagnosis bank changed.')
    with np.load(path) as z:
        bank = {key: z[key] for key in z.files if key.startswith(('fit_', 'heldout_'))}
    env = make_env()
    try:
        maze = env.unwrapped.maze_map.copy()
    finally:
        env.close()
    result = {'bank_sha256': sha256(path), 'step': TARGET_STEP, 'architectures': {}}
    for name, policy in policies.items():
        result['architectures'][name] = {}
        @jax.jit
        def predict(s, g):
            return policy.states['proposal'](s, g)
        for split in ('fit', 'heldout'):
            s = policy.transform.encode(bank[split + '_s'])
            g = policy.transform.encode(bank[split + '_g'])
            output_z = np.concatenate([np.asarray(predict(*batch))[:n] for n, batch in policy._batches(s, g)])
            if not np.isfinite(output_z).all():
                raise ValueError('Nonfinite proposal diagnosis output.')
            raw, legal, qnorm = policy.transform.decode(output_z)
            target = bank[split + '_u']
            squared = (output_z - policy.transform.encode(target)) ** 2
            result['architectures'][name][split] = {
                **geometry(raw, policy.transform, maze),
                'original_support_valid_rate': float(legal.mean()),
                'raw_head_quaternion_invalid_rate': float((qnorm < 1e-6).mean()),
                'normalized_mse': float(squared.mean()),
                'xy_rmse_m': float(np.sqrt(np.mean(np.sum((raw[:, :2] - target[:, :2]) ** 2, axis=1)))),
                'group_mse': {group: float(squared[:, a:b].mean()) for group, a, b in
                              [('xy', 0, 2), ('quat', 3, 7), ('joints', 7, 15), ('velocities', 15, 29)]}}
        del predict
    historical = PERIODIC / f'seed_{policies["hrm"].seed:03d}' / 'proposal_diagnosis.json'
    result['hrm_100k'] = next(x for x in json.loads(historical.read_text())['curves'] if x['step'] == 100000)
    write(output / 'proposal_diagnosis.json', result)
    return result


def exit_scores(policy_100k, critic, reference, tasks, source):
    """Score historical exits without rerunning or changing their low actor."""
    from impls.legacy.evaluation.value_validation import pair_ranking
    candidates = np.asarray(source['candidates'], np.float32)
    available = np.asarray(source['available'], bool)
    task_by_id = {t['task_id']: t for t in tasks}
    selected_tasks = [task_by_id[i] for i in source['task_ids']]
    n = len(selected_tasks)
    s = np.asarray([t['initial'] for t in selected_tasks])
    g = np.asarray([t['goal'] for t in selected_tasks])
    low, _, _ = policy_100k.values(s, candidates, g)
    rho = np.clip(1 + .01 * low, 0, 1)
    @jax.jit
    def distance(a, b):
        return critic(a, b, method='distance').mean(0)
    def evaluate(a, b):
        return np.asarray(distance(policy_100k.transform.encode(a), policy_100k.transform.encode(b)))
    remaining = evaluate(candidates.reshape(-1, 29), np.repeat(g, 4, axis=0)).reshape(n, 4)
    delta = evaluate(s, g)[:, None] - remaining
    safe = np.where(rho > 0, rho, 1.)
    active = np.linalg.norm(candidates[:, :, :2] - s[:, None, :2], axis=-1) > .5
    raw = available & active & (rho > 0) & np.isfinite(remaining)
    _, legal, _ = policy_100k.transform.decode(policy_100k.transform.encode(candidates))
    envelope = json.loads((VALUE_STUDY / 'protocol.json').read_text())['envelope']
    gate = raw & legal & np.all(errors(s[:, None], candidates) <= envelope, axis=-1) & (rho >= .1)
    scores = {'Q0': -remaining, 'Q1': np.log(.995) / np.log(.99) * np.log(safe) - remaining,
              'Q2': rho ** 2 * delta, 'signed': np.where(delta >= 0, rho ** 2 * delta, delta / safe ** 2),
              'rho_only': rho, 'euclidean': -np.linalg.norm(candidates[:, :, :2] - g[:, None, :2], axis=-1),
              'grid_reference': -np.array([[reference.distance(u, goal) for u in cc] for cc, goal in zip(candidates, g)])}
    costs = np.full((n, 4), 2000.)
    successes = np.zeros((n, 4), bool)
    seen = set()
    for row in source['outcomes']:
        i, j = row['query_index'], row['candidate_id']
        if (i, j) in seen or not available[i, j]:
            raise ValueError('Invalid or duplicate frozen exit outcome.')
        seen.add((i, j)); costs[i, j] = row['restricted_steps']; successes[i, j] = row['success']
    if len(seen) != int(available.sum()):
        raise ValueError('Missing frozen exit outcome.')
    return {mode: {name: pair_ranking(score, costs, valid, successes=successes)
                   for name, score in scores.items()} for mode, valid in [('raw_active', raw), ('common_gate', gate)]}


def score_frozen_value(policy, output):
    from impls.legacy.experiments.validate_values import score_checkpoint
    from impls.legacy.evaluation.value_validation import MapReference
    protocol = json.loads((VALUE_STUDY / 'protocol.json').read_text())
    for name, key in [('banks.npz', 'bank_sha256'), ('tasks.json', 'tasks_sha256')]:
        if sha256(VALUE_STUDY / name) != protocol[key]:
            raise ValueError(f'Frozen value bank changed: {name}')
    source = VALUE_STUDY / f'seed_{policy.seed:03d}'
    old_checkpoint = Path(protocol['checkpoints'][str(policy.seed)])
    if sha256(old_checkpoint) != protocol['checkpoint_sha256'][str(policy.seed)]:
        raise ValueError('Frozen low policy checkpoint changed.')
    old = FrozenPolicy(old_checkpoint, current_root=ROOT)
    if old.config['normalization'] != policy.config['normalization']:
        raise ValueError('New critic and historical bank normalization differ.')
    with np.load(VALUE_STUDY / 'banks.npz') as z:
        bank = {key: z[key] for key in z.files}
    with np.load(source / 'candidates.npz') as z:
        candidates = z['states']
    tasks = json.loads((VALUE_STUDY / 'tasks.json').read_text())['tasks']
    reference = MapReference(bank['reference_maze'], bank['reference_edge_keys'], bank['reference_commands'])
    folder = output / 'frozen_value'; folder.mkdir(exist_ok=True)
    # score_checkpoint reads root.parent/protocol.json for this unchanged gate.
    result = score_checkpoint(old, policy.states['mqe'], bank, tasks, candidates, reference,
        json.loads((source / 'outcomes.json').read_text()),
        json.loads((source / 'nominal_outcomes.json').read_text()),
        json.loads((source / 'local_outcomes.json').read_text()), TARGET_STEP, folder)
    with np.load(source / 'predictions_0100000.npz') as z:
        historical_low = z['low']
    with np.load(folder / f'predictions_{TARGET_STEP:07d}.npz') as z:
        new_low = z['low']
        # CPU smoke checks and GPU evaluation can differ by a few float32 ULPs.
        # Checkpoint SHA is the exact controller identity check; this verifies
        # numerical agreement without demanding cross-device bit identity.
        np.testing.assert_allclose(new_low, historical_low, rtol=2e-6, atol=3e-5)
    exit_source = json.loads((source / 'exit_diagnostic.json').read_text())
    exits = exit_scores(old, policy.states['mqe'], reference, tasks, exit_source)
    write(folder / 'exit_scores.json', {'step': TARGET_STEP, 'scores': exits})
    history = {str(step): json.loads((source / f'scores_{step:07d}.json').read_text())
               for step in (100000, 200000)}
    result['history'] = history
    result['exits'] = {'100000': exit_source['steps']['100000'],
                       '200000': exit_source['steps']['200000'], str(TARGET_STEP): exits}
    result['fixed_low_predictions_bitwise_identical'] = bool(np.array_equal(new_low, historical_low))
    result['fixed_low_predictions_max_abs_difference'] = float(np.max(np.abs(new_low - historical_low)))
    result['fixed_low_checkpoint_sha256'] = sha256(old_checkpoint)
    result['interpretation'] = '只替换MQE；起点、候选、10万步low及过去执行结果不变。地图帮助续程，不能作为独立导航成功率。'
    result['input_sha256'] = {name: sha256(source / name) for name in
                            ('candidates.npz', 'outcomes.json', 'nominal_outcomes.json', 'local_outcomes.json', 'exit_diagnostic.json')}
    del old
    return result


def navigation_summary(records):
    result = []
    for name in dict.fromkeys(r['condition_name'] for r in records):
        rows = [r for r in records if r['condition_name'] == name]
        first = rows[0]
        result.append({'condition': name, 'architecture': first['architecture'], 'section': first['section'],
                       'tasks': len(rows), 'successes': sum(r['success'] for r in rows),
                       'success_rate': float(np.mean([r['success'] for r in rows])),
                       'mean_restricted_steps': float(np.mean([r['restricted_steps'] for r in rows])),
                       'no_valid_candidate': sum(r['reason'] == 'no_valid_candidate' for r in rows),
                       'bands': {band: {'tasks': len(rr), 'successes': sum(r['success'] for r in rr)}
                                 for band in ('same', 'near', 'middle', 'far')
                                 if (rr := [r for r in rows if r['band'] == band])}})
    return result


def historical_navigation(seed):
    """Only matched historical controllers; never substitute map-assisted runs."""
    records = []
    for row in json.loads((PERIODIC / f'seed_{seed:03d}' / 'records.json').read_text()):
        old = row['condition']
        if old in ('Q0_C25', 'Q1_C25', 'Q2_C25'):
            name = 'main_hrm_K4_' + old[:2]
        elif old == 'signed_C25':
            name = 'periodic_hrm_K4_signed_C25'
        else:
            name = 'periodic_hrm_K4_' + old
        records.append(dict(row, architecture='hrm', section=name.split('_')[0], condition_name=name))
    for row in json.loads((OLD / f'seed_{seed:03d}' / 'closed_loop_records.json').read_text()):
        name = row['condition'] if isinstance(row['condition'], str) else row['condition']['name']
        records.append(dict(row, architecture='hrm', section='historical_full', condition_name='historical_full_hrm_' + name))
    return navigation_summary(records)


def render_report(summaries, target):
    """One plain-language report, usable for one worker or both seeds."""
    nav = [r for summary in summaries for r in summary['navigation']]
    combined = []
    historical = [r for summary in summaries for r in summary.get('historical_navigation', [])]
    for name in dict.fromkeys(r['condition'] for r in nav):
        rr = [r for r in nav if r['condition'] == name]
        n = sum(r['tasks'] for r in rr); success = sum(r['successes'] for r in rr)
        combined.append({**rr[0], 'tasks': n, 'successes': success,
                         'success_rate': success / n,
                         'no_valid_candidate': sum(r['no_valid_candidate'] for r in rr),
                         'mean_restricted_steps': sum(r['mean_restricted_steps'] * r['tasks'] for r in rr) / n,
                         'bands': {band: {'tasks': sum(r['bands'].get(band, {}).get('tasks', 0) for r in rr),
                                          'successes': sum(r['bands'].get(band, {}).get('successes', 0) for r in rr)}
                                   for band in ('same', 'near', 'middle', 'far')}})
    body = ['<h1>100万步：HRM与MLP对照</h1>',
            '<p>两种高层模型使用相同训练样本和训练次数，参数量接近；下层控制器和MQE完全共享。MLP每次前向计算更少，因此这不是相同计算量的比较。</p>',
            '<p><b>下面的完整导航没有地图带路。</b>位置距终点不超过0.5米即成功。主实验每执行最多25步重新规划，也可在提前到达局部目标后规划；没有候选重试或失败回退。</p>']
    for section, title in [('main', '完整导航：主要对照'), ('periodic', '补充：改变重新规划间隔和评分'), ('historical_full', '历史规则复现：要求整个state到达')]:
        body.append(f'<h2>{title}</h2><table><tr><th>条件</th><th>成功/任务数</th><th>成功率</th><th>同规则10万步</th><th>近/中/远成功数</th><th>没有可用候选而停止</th><th>平均步数（失败记2000）</th></tr>')
        for row in combined:
            if row['section'] == section:
                past = [r for r in historical if r['condition'] == row['condition']]
                past_text = f'{sum(r["successes"] for r in past)}/{sum(r["tasks"] for r in past)}' if past else '未做同规则测试'
                bands = '，'.join(f'{row["bands"][b]["successes"]}/{row["bands"][b]["tasks"]}' for b in ('near', 'middle', 'far'))
                body.append(f'<tr><td>{html.escape(row["condition"])}</td><td>{row["successes"]}/{row["tasks"]}</td><td>{row["success_rate"]:.1%}</td><td>{past_text}</td><td>{bands}</td><td>{row["no_valid_candidate"]}</td><td>{row["mean_restricted_steps"]:.1f}</td></tr>')
        body.append('</table>')
    body.append('<h2>生成目标的质量</h2><p>位置误差是预测目标与真实监督目标的差距；墙内比例只检查位置，不代表完整物理合法性。拟合集见过这些训练数据，留出集没有参与训练。</p><table><tr><th>训练seed</th><th>模型</th><th>数据</th><th>位置误差（米）</th><th>墙内或地图外</th></tr>')
    for summary in summaries:
        diag = summary['proposal_diagnosis']
        for architecture, splits in diag['architectures'].items():
            for split, row in splits.items():
                body.append(f'<tr><td>{summary["seed"]}</td><td>{architecture.upper()} 100万</td><td>{"拟合集" if split == "fit" else "留出集"}</td><td>{row["xy_rmse_m"]:.2f}</td><td>{row["wall_or_outside_rate"]:.1%}</td></tr>')
        for split in ('fit', 'heldout'):
            row = diag['hrm_100k'][split]
            body.append(f'<tr><td>{summary["seed"]}</td><td>HRM 10万</td><td>{"拟合集" if split == "fit" else "留出集"}</td><td>{row["xy_rmse_m"]:.2f}</td><td>{row["wall_or_outside_rate"]:.1%}</td></tr>')
    body.append('</table><h2>单独检查MQE是否进步</h2><p>这一部分保持10万步的下层、候选和执行记录不变，只更换MQE。执行记录后半段曾使用地图带路；这些百分比是比较两个选择时判断对的比例，不是自主导航成功率。50%约为随机判断。</p><table><tr><th>seed</th><th>MQE训练步</th><th>真实状态剩余耗时判断</th><th>真实通道方向 Q0判断</th><th>旧HRM候选 Q0判断</th></tr>')
    for summary in summaries:
        value = summary['frozen_value']
        for step in ('100000', '200000', str(TARGET_STEP)):
            row = value if step == str(TARGET_STEP) else value['history'][step]
            values = [row['nominal_high_value']['mqe']['pair_accuracy'],
                      value['exits'][step]['raw_active']['Q0']['pair_accuracy'],
                      row['Q']['hrm']['raw_active']['Q0']['pair_accuracy']]
            cells = ''.join(f'<td>{v:.1%}</td>' if v is not None else '<td>无足够比较</td>' for v in values)
            body.append(f'<tr><td>{summary["seed"]}</td><td>{step}</td>{cells}</tr>')
    body.append('</table><p>本轮使用固定检查点，未根据结果挑选最佳训练步。两次训练seed尚不足以确定算法普遍优劣；应共同查看近、中、远距离结果和失败原因。详细数值与逐任务记录保存在各seed评估目录。</p>')
    target.write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>100万步 HRM/MLP</title><style>body{font-family:system-ui;max-width:1250px;margin:32px auto;padding:0 24px;line-height:1.65;color:#183345}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px 13px;border-bottom:1px solid #dce5e9;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eff5f7}h2{margin-top:36px}</style>' + ''.join(body) + '</html>')


def run_evaluation(checkpoint: Path, output: Path, campaign: Path):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        raise FileExistsError('A completed evaluation already exists; refusing overwrite.')
    policy = ComparisonPolicy(checkpoint, campaign)
    policies = {'hrm': policy, 'mlp': policy.with_architecture('mlp')}
    old_protocol = json.loads((OLD / 'protocol.json').read_text())
    tasks_path = OLD / 'tasks.json'
    if sha256(tasks_path) != old_protocol['task_manifest_sha256']:
        raise ValueError('Original 200-task manifest SHA256 mismatch.')
    all_tasks = json.loads(tasks_path.read_text())['tasks']
    tasks = [t for t in all_tasks if np.linalg.norm(np.asarray(t['initial'])[:2] - np.asarray(t['goal'])[:2]) > .5]
    if len(all_tasks) != 200 or len(tasks) != 167:
        raise ValueError('Historical task set changed (expected 200, including 167 XY-active).')
    envelope = old_protocol['fit_only_envelope']
    write(output / 'protocol.json', {'created_at': stamp(), 'checkpoint': policy.provenance,
        'tasks_sha256': sha256(tasks_path), 'envelope': envelope, 'temperature': .1, 'rho_min': .1,
        'main_tasks': len(tasks), 'excluded_already_at_position': len(all_tasks) - len(tasks),
        'full_state_historical_tasks': len(all_tasks), 'no_retry': True, 'no_fallback': True,
        'main_conditions': MAIN_CONDITIONS, 'periodic_conditions': EXTRA_CONDITIONS,
        'historical_full_conditions': FULL_CONDITIONS,
        'frozen_value_note': 'Only new MQE paired with historical100k low and previously collected map-assisted outcomes.'})
    phase(output, 'proposal_diagnosis', seed=policy.seed)
    diagnosis = proposal_diagnosis(policies, output)
    jobs = [('shared', 'main', dict(name='g_only', mode='g_only', k=1, scorer=0, eta=2.), tasks, 'xy', None)]
    for architecture in policies:
        jobs += [(architecture, 'main', c, tasks, 'xy', 25) for c in MAIN_CONDITIONS]
        jobs += [(architecture, 'periodic', c, tasks, 'xy', c['period']) for c in EXTRA_CONDITIONS]
    jobs += [('hrm', 'historical_full', c, all_tasks, 'full', None) for c in FULL_CONDITIONS]
    records = []; checks = []
    with zipfile.ZipFile(output / 'trajectories.npz', 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for architecture, section, cond, subset, mode, period in jobs:
            name = f'{section}_{architecture}_{cond["name"]}'
            phase(output, 'navigation', condition=name, done=0, total=len(subset))
            rows, packed = rollout_batch(policies['hrm' if architecture == 'shared' else architecture], subset,
                cond, np.asarray(envelope), .1, .1, local_budget=100, global_budget=2000,
                batch_size=32, success_mode=mode, replan_interval=period,
                progress_callback=lambda done, total, batch: phase(output, 'navigation', condition=name, done=done, total=total))
            checks.append({'condition': name, **verify_trace(rows, packed, subset, mode)})
            for row in rows:
                row.update(architecture=architecture, section=section, condition_name=name)
            records.extend(rows)
            pack_into(archive, name, packed)
            write(output / 'records.json', records)
            write(output / 'navigation_progress.json', navigation_summary(records))
            del packed, rows
            gc.collect()
    phase(output, 'score_frozen_100k_outcomes', seed=policy.seed)
    value = score_frozen_value(policy, output)
    summary = {'completed_at': stamp(), 'seed': policy.seed, 'checkpoint': policy.provenance,
               'rollouts': len(records), 'navigation': navigation_summary(records),
               'historical_navigation': historical_navigation(policy.seed),
               'proposal_diagnosis': diagnosis, 'frozen_value': value, 'trace_checks': checks}
    render_report([summary], output / 'report.html')
    write(output / 'summary.json', summary)
    write(output / 'run.json', {'status': 'completed', 'completed_at': stamp(), 'rollouts': len(records), 'seed': policy.seed})
    return summary


def merge_reports(campaign):
    campaign = Path(campaign)
    paths = sorted(p for p in campaign.glob('seed_*/**/summary.json')
                   if 'navigation' in json.loads(p.read_text()))
    summaries = [json.loads(p.read_text()) for p in paths]
    if len(summaries) != 2 or {s['seed'] for s in summaries} != {0, 1}:
        raise ValueError('Merged report requires exactly one completed evaluation per seed.')
    render_report(summaries, campaign / 'report.html')
    write(campaign / 'evaluation_summary.json', {'seed_summaries': [str(p) for p in paths],
          'rollouts': sum(s['rollouts'] for s in summaries), 'completed_at': stamp(),
          'navigation': {str(s['seed']): s['navigation'] for s in summaries}})
    return campaign / 'report.html'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--merge', action='store_true')
    args = parser.parse_args()
    if args.merge:
        merge_reports(args.campaign)
    elif args.checkpoint is not None and args.output is not None:
        run_evaluation(args.checkpoint, args.output, args.campaign)
    else:
        parser.error('--checkpoint and --output are required without --merge')

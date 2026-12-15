
"""Audit episode ledgers and render the paired AQM comparison."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from impls.runtime.artifacts import read, sha, write
from .controller import ARMS, COUNTERS
from .eval_runner import NATIVE, PORT, exact_float_array, match_episode
from .metric import BODIES, EVAL_SEED, LIMITS, METHODS, SOURCE

ORDER = (NATIVE, *ARMS, PORT)
LABELS = ('Native', 'AQM Static', 'AQM +Timeout Pruning', 'IQE Port Graph')
PORT_COUNTERS = ('replans', 'strict_plans', 'fallback_plans', 'failed_plans',
                 'off_path_replans', 'used_fallback')


def verify_preflight(root, body, baseline):
    output = root / 'preflight' / body / 'gcbc'
    state, receipt = (read(output / file) for file in ('status.json', 'inputs.json'))
    if (state['status'], state['paired_episodes'], state['matched_rollouts'],
        receipt['tested_limit']) != ('completed', 2, 4, 30):
        raise ValueError(f'Invalid preflight receipt: {body}')
    baseline_rows = read(baseline / 'preflight' / body / 'gcbc' / PORT / 'records.json')
    observed = {}
    for arm in ARMS:
        rows = read(output / arm / 'records.json')
        for row, old in zip(rows, baseline_rows, strict=True):
            match_episode(row, old)
            if not 1 <= row['steps'] <= 30:
                raise ValueError(f'Invalid preflight step count: {body}/{arm}')
        observed[arm] = [r['steps'] for r in rows]
    return dict(paired=2, matched_rollouts=4, max_steps=30, observed_steps=observed)


def audit_steps(path, pairs, arm):
    with np.load(path, allow_pickle=False) as data:
        steps, offsets = data['steps'], data['offsets']
    np.testing.assert_array_equal(np.diff(offsets), [p[arm]['steps'] for p in pairs])
    if offsets[0] != 0 or offsets[-1] != len(steps):
        raise ValueError(f'Controller ledger offset mismatch: {path}')
    for pair, lo, hi in zip(pairs, offsets[:-1], offsets[1:], strict=True):
        frame = steps[lo:hi]
        row = pair[arm]
        for source, key in (('disconnected', 'disconnections'), ('direct_to_goal', 'direct_to_goal')):
            if frame[source].sum() != row[key]:
                raise ValueError(f'Diagnostic count mismatch: {path}/{key}')
        for source, key in (('waypoint_iqe', 'waypoint_iqe_sum'), ('planner_ns', 'planner_ns_sum')):
            if not exact_float_array(frame[source].sum(), row[key]):
                raise ValueError(f'Diagnostic sum mismatch: {path}/{key}')


def audit_cell(root, body, method, calibration, baseline):
    label = f'{body}/{method}'
    cell, baseline = root / label, baseline / label
    receipt, state = (read(cell / file) for file in ('inputs.json', 'status.json'))
    if (state['status'], state['paired_episodes'], state['matched_rollouts'],
        receipt['eval_seed'], receipt['tested_limit'], receipt['official_limit'],
        receipt['rollout_batch_size'], receipt['temperature']) != (
            'completed', 50, 100, EVAL_SEED, LIMITS[body], LIMITS[body], 10, 0.):
        raise ValueError(f'Invalid formal receipt: {label}')
    if receipt['keypoints']['keypoint_sha256'] != calibration['keypoints_sha256']:
        raise ValueError(f'Keypoint identity mismatch: {label}')
    names = dict(schedule=baseline / 'episodes.json', native=baseline / NATIVE / 'records.json',
                 port=baseline / PORT / 'records.json')
    if (any(sha(path) != receipt['baseline']['sha256'][key] for key, path in names.items())
            or (cell / 'episodes.json').read_bytes() != names['schedule'].read_bytes()):
        raise ValueError(f'Baseline data changed: {label}')
    legacy_pairs = read(baseline / 'pairs.json')
    recorded = [read((cell if arm in ARMS else baseline) / arm / 'records.json') for arm in ORDER]
    pairs = read(cell / 'pairs.json')
    if len(pairs) != 50:
        raise ValueError(f'Expected 50 paired episodes: {label}')
    for pair, old, *records in zip(pairs, legacy_pairs, *recorded, strict=True):
        for arm, row in zip(ORDER, records, strict=True):
            match_episode(row, pair)
            if not isinstance(row['success'], bool) or not 0 < row['steps'] <= LIMITS[body]:
                raise ValueError(f'Invalid outcome: {label}/{arm}')
            if any(row[key] != pair[arm][key] for key in ('success', 'steps')):
                raise ValueError(f'Outcome differs from raw ledger: {label}/{arm}')
        for field in PORT_COUNTERS + ('mean_subgoal_iqe',):
            pair[PORT][field] = old[PORT][field]
        pair.update(body=body, method=method)
    for arm in ARMS:
        audit_steps(cell / arm / 'controller_steps.npz', pairs, arm)
    info = read(baseline / 'inputs.json')
    graph = {k: info[k] for k in ('fragments', 'frames', 'seams', 'kept_seams')}
    parity = dict(pairs=len(pairs), matched_rollouts=len(pairs) * 2,
                  baseline_schedule_sha256=sha(names['schedule']))
    return pairs, receipt, parity, graph


def bootstrap_delta(rows, arm, reference):
    # Keep common episode indices together across bodies and policies.
    by_task = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_task[r['task']][r['episode']].append(int(r[arm]['success']) - int(r[reference]['success']))
    weights = []
    rng = np.random.default_rng(20261216)
    for episodes in by_task.values():
        effects = np.asarray([mean(episodes[k]) for k in sorted(episodes)])
        picks = rng.integers(len(effects), size=(20000, len(effects)))
        weights.append(effects[picks].mean(axis=1))
    return np.percentile(np.mean(weights, axis=0), (2.5, 97.5)).tolist()


def paired(rows, arm, reference):
    win, loss, both, faster, slower = 0, 0, 0, 0, 0
    for row in rows:
        a, b = row[arm], row[reference]
        win += a['success'] and not b['success']
        loss += b['success'] and not a['success']
        if a['success'] and b['success']:
            both += 1
            faster += a['steps'] < b['steps']
            slower += a['steps'] > b['steps']
    return dict(wins=win, losses=loss, ties=len(rows) - win - loss,
                both_success=both, neither_success=len(rows) - win - loss - both,
                both_success_steps=dict(faster=faster, slower=slower, equal=both - faster - slower),
                success_rate_delta=(win - loss) / len(rows),
                success_rate_delta_bootstrap_95=bootstrap_delta(rows, arm, reference))


def summarize(rows):
    arms = {}
    for arm in ORDER:
        records = [r[arm] for r in rows]
        completed = [r['steps'] for r in records if r['success']]
        count, steps = len(rows), sum(r['steps'] for r in records)
        stats = dict(episodes=count, successes=len(completed), success_rate=len(completed) / count,
                     mean_success_steps=mean(completed) if completed else None, rollout_steps=steps)
        if arm != PORT:
            stats['paired_vs_port'] = paired(rows, arm, PORT)
        if arm == PORT:
            d = {k: sum(r[k] for r in records) for k in PORT_COUNTERS}
            d['mean_waypoint_iqe'] = sum(r['mean_subgoal_iqe'] * r['steps'] for r in records) / steps
            stats['diagnostics'] = d
        if arm in ARMS:
            d = {k: sum(r[k] for r in records) for k in COUNTERS}
            d.update(mean_waypoint_iqe=sum(r['waypoint_iqe_sum'] for r in records) / steps,
                     mean_planner_ms=sum(r['planner_ns_sum'] for r in records) / steps / 1e6,
                     direct_to_goal_fraction=d['direct_to_goal'] / steps,
                     disconnection_fraction=d['disconnections'] / steps)
            stats['diagnostics'] = d
        arms[arm] = stats
    graphs = [r[ARMS[0]] for r in rows]
    delta = [r['delta'] for r in graphs]
    return dict(arms=arms, pruning_vs_static=paired(rows, ARMS[1], ARMS[0]),
                graph=dict(delta_min=min(delta), delta_mean=mean(delta), delta_max=max(delta),
                           directed_edges_mean=mean(r['directed_edges'] for r in graphs),
                           reachable_fraction_mean=mean(r['reachable_fraction'] for r in graphs),
                           start_reaches_goal=sum(r['start_reaches_goal'] for r in graphs),
                           episodes=len(rows)))


def grouped(rows, fields):
    partitions = defaultdict(list)
    for row in rows:
        name = '/'.join(str(row[f]) for f in fields) if fields else 'All'
        partitions[name].append(row)
    return {key: summarize(group) for key, group in partitions.items()}


def result_cell(stats):
    s = stats['mean_success_steps']
    steps = '—' if s is None else f'{s:.1f}'
    return f"{stats['successes']}/{stats['episodes']} ({stats['success_rate']:.1%}) · {steps}"


def wlt(stats):
    return f"{stats['wins']}/{stats['losses']}/{stats['ties']}"


def markdown(data):
    line = [
        '# Giant-Stitch AQM 与 IQE Port Graph 配对评估', '',
        '✅ 正式评估覆盖 450 个配对输入及 900 条新 rollout。逐回合核验任务、回合序号、环境与 actor seed、完整初始观测和目标。三种机体各有两对 GCBC 预检，每臂每回合上限 30 步。', '',
        '## 作业与冻结输入', '',
        '| 阶段 | Slurm | 节点 | JAX | MuJoCo | GPU 分配 | 渲染 |',
        '|---|---:|---|---|---|---:|---|',
        '| Native / IQE Port Graph | 8095 | cccl3 | 0.10.2 | 3.10.0 | 0 | llvmpipe |',
    ]
    for stage, r in data['runtime'].items():
        line.append(f"| {stage} | {r['slurm_job_id']} | {r['node']} | {r['jax']} | {r['mujoco']} | 0 | {r['renderer'] or '—'} |")
    line += ['', f"冻结源码位于 {data['source']}，复制自 8095 的冻结源码。原清单 1,189 项均通过 SHA-256 校验。正式阶段与 8095 一样并发九个机体 × 策略 worker，每组绑定 8 个物理核。", '',
             '### 单元测试', '', '~~~text', data['tests'].strip(), '~~~', '',
             '### SHA-256 核验', '',
             '| 输入 | SHA-256 |', '|---|---|']
    for body, cal in data['calibration'].items():
        line.append(f"| {body} IQE 1M | {cal['sha256']['checkpoint']} |")
        line.append(f"| {body} train NPZ | {cal['sha256']['archive']} |")
        line.append(f"| {body} AQM keypoints | {cal['keypoints_sha256']} |")
    for cell, receipt in data['inputs'].items():
        line.append(f"| {cell} actor seed 0 / 1M | {receipt['baseline']['checkpoint_sha256']} |")
    line += [f"| AQM Distance 网络参考源码 | {data['calibration']['point']['sha256']['official_aqm']} |", '',
             'IQE checkpoint SHA-256 与 8095 的逐组产物和训练回执相符。Actor SHA-256 与 5388 训练清单、checkpoint sidecar 及 8095 策略记录相符。冻结恢复复用 8095 的 scoring.restore 和 Policy，温度为 0，eval seed 为 1874364848。时限为 Point 1,000、Ant 1,000、Humanoid 4,000 步。', '',
             '| 机体 | 离线见证最大绝对 head 误差（IQE） | 正式 keypoint 见证最大绝对 head 误差（该机体最大，IQE） |',
             '|---|---:|---:|']
    for body in BODIES:
        offline = data['calibration'][body]['encoder']['max_abs_upstream_head_error']
        online = max(data['inputs'][f'{body}/{method}']['keypoints']['encoder']
                     ['max_abs_upstream_head_error'] for method in METHODS)
        line.append(f'| {body} | {offline:.3g} | {online:.3g} |')
    line += ['', '缓存距离使用 8095 的双 head 正部 max/mean 规约。单测把 C++ 核与 8095 的 NumPy 规约逐项核对，绝对容差为 1e-12。表中误差来自各 24 对真实观测与 AQM 原始端到端网络的核对。', '',
             '## 离线校准', '',
             '每个机体均匀有放回抽样 2,048 组，每组 512 个完整观测，seed 为 20261214。用 argmax(edges.sum(axis=1)) 选首点，同度时取最小索引，无边时取 0，修正上游扁平索引 argmax(edges)。每档半径先最大化保留节点数，再最小化保留节点的有向逆距离能量，完全平局时取最早抽样。', '',
             'Ant 固定 R=10。Point 与 Humanoid 依次优先 120–350 个节点、单个强连通分量、较高训练网格覆盖率、较高双向 IQE 覆盖率、较小节点数偏差、较小 R。网格用 4 个世界单位宽的 XY 栅格，以训练观测所占网格为分母。XY 及双向 IQE 覆盖率用独立 seed 20261215 从训练集抽取的 8,192 个见证点。', '',
             '| 机体 | R（IQE） | 选中 | M | Δ（IQE） | 有向边 | 强连通分量 | 有向可达率 | 训练网格覆盖率 | XY 4 单位覆盖率 | 双向 IQE < R 覆盖率 | 能量 | 抽样编号 |',
             '|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for body, cal in data['calibration'].items():
        for r in cal['table']:
            selected = '✓' if r['R'] == cal['selected_R'] else ''
            line.append(f"| {body} | {r['R']:g} | {selected} | {r['M']} | {r['delta']:.3f} | "
                        f"{r['directed_edges']} | {r['strong_components']} | {r['reachable_fraction']:.1%} | "
                        f"{r['train_cell_coverage']:.1%} | {r['train_xy_within_4_fraction']:.1%} | "
                        f"{r['train_bidirectional_iqe_coverage']:.1%} | {r['energy']:.3f} | {r['winning_attempt']} |")
    line += ['', '## 闭环结果', '',
             '每格为 OGBench 成功数/回合数（成功率）及该臂成功回合的平均步数。胜/负分别为该臂独有成功及 Port Graph 独有成功。两臂同成或同败为平。JSON 另记录双方都成功时的步数快/慢/相等次数及成功率差的 95% bootstrap 区间。Bootstrap 在任务内重采样回合编号，跨机体与策略共享编号的记录一起重采样。', '']
    headings = dict(overall='总体', by_body='按机体', by_policy='按策略', by_task='按任务',
                    by_cell='机体 × 策略', by_cell_task='机体 × 策略 × 任务')
    for name, section in data['results'].items():
        line += [f'### {headings[name]}', '',
                 '| 分组 | Native | AQM Static | AQM +Timeout Pruning | IQE Port Graph | Native 胜/负/平 | Static 胜/负/平 | Pruning 胜/负/平 |',
                 '|---|---|---|---|---|---|---|---|']
        for key, entry in section.items():
            arms = entry['arms']
            results = [result_cell(arms[a]) for a in ORDER]
            comparisons = [wlt(arms[a]['paired_vs_port']) for a in (NATIVE, *ARMS)]
            line.append('| ' + ' | '.join([key, *results, *comparisons]) + ' |')
        line.append('')
    line += ['### Pruning 对 Static 的直接配对', '',
             '| 分组 | 胜/负/平 | 成功率差（百分点） | 95% bootstrap（百分点） |',
             '|---|---:|---:|---:|']
    for group in ('overall', 'by_body', 'by_cell'):
        for label, entry in data['results'][group].items():
            comp = entry['pruning_vs_static']
            lo, hi = comp['success_rate_delta_bootstrap_95']
            line.append(f"| {label} | {wlt(comp)} | {comp['success_rate_delta']*100:+.1f} | [{lo*100:+.1f}, {hi*100:+.1f}] |")
    line += ['', '## 建图和执行诊断', '',
             '每对 AQM 回合的初始图相同。固定 keypoints 加入回合起点和全状态目标后，逐回合计算 Δ 和 Floyd–Warshall。断连时 Static 延续上游 argmin 的首索引行为。Pruning 在首索引已隔离时取第一个未隔离节点。目标节点保留零对角线，goal timeout 后若再次选中目标则重置计时器。', '',
             '| 机体 × 策略 | M | Δ 均值 [最小, 最大]（IQE） | 平均有向边数 | 平均有向可达率 | 起点可达目标/回合 |',
             '|---|---:|---:|---:|---:|---:|']
    for label, entry in data['results']['by_cell'].items():
        g = entry['graph']
        m = data['inputs'][label]['keypoints']['count']
        line.append(f"| {label} | {m} | {g['delta_mean']:.2f} [{g['delta_min']:.2f}, {g['delta_max']:.2f}] | "
                    f"{g['directed_edges_mean']:.1f} | {g['reachable_fraction_mean']:.1%} | "
                    f"{g['start_reaches_goal']}/{g['episodes']} |")
    line += ['', 'AQM 延迟为每批 planner 耗时除以当步活跃回合数，再按动作步聚合，包含编码、图初始化、Floyd–Warshall 重算和选点。断连与直达按下发动作步计，断连时仍可能下发目标节点。移除边只计由有限值变为无穷的有向非对角项。', '',
             '| 分组 | AQM 臂 | 步数 | Timeout/prune/FW | 移除边 | 隔离点 | Goal timeout 重选 | 断连步 | 直达步 | 路标均距（IQE） | Planner ms/步 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for group in ('overall', 'by_body', 'by_cell'):
        for label, entry in data['results'][group].items():
            for arm, arm_label in zip(ARMS, LABELS[1:3], strict=True):
                stats = entry['arms'][arm]
                d = stats['diagnostics']
                line.append(f"| {label} | {arm_label} | {stats['rollout_steps']} | "
                            f"{d['timeouts']}/{d['prune_events']}/{d['fw_recomputes']} | {d['edges_removed']} | "
                            f"{d['vertices_isolated']} | {d['goal_timeout_reselect']} | "
                            f"{d['disconnections']} ({d['disconnection_fraction']:.1%}) | "
                            f"{d['direct_to_goal']} ({d['direct_to_goal_fraction']:.1%}) | "
                            f"{d['mean_waypoint_iqe']:.2f} | {d['mean_planner_ms']:.3f} |")
    line += ['', '8095 Port Graph 诊断沿用原作业计数口径。', '',
             '| 机体 × 策略 | 片段 | 记录帧 | 保留 seam/原 seam | 重规划 | Strict | Fallback | 无路 | Off-path | 用过 fallback 的回合 | 路标均距（IQE） |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label, entry in data['results']['by_cell'].items():
        g = data['port_graphs'][label]
        d = entry['arms'][PORT]['diagnostics']
        line.append(f"| {label} | {g['fragments']} | {g['frames']} | {g['kept_seams']}/{g['seams']} | "
                    f"{d['replans']} | {d['strict_plans']} | {d['fallback_plans']} | {d['failed_plans']} | "
                    f"{d['off_path_replans']} | {d['used_fallback']} | {d['mean_waypoint_iqe']:.2f} |")
    line += ['', '## 复核入口', '',
             f"- 远端产物根为 {data['artifact_root']}。comparison.json 包含全部分组统计、预检和输入记录。",
             '- 每组 pairs.json 保存逐回合四臂结果。各 AQM 臂保存 records.json、trajectories.npz 与 controller_steps.npz。',
             '- keypoints/freeze.sha256 锁定三种机体的 keypoints.npz 与 calibration.json。',
             '- AQM 参考 [Ubisoft AQM README](https://github.com/ubisoft/ubisoft-laforge-aqm/blob/d59948541b4ed438903711250ec9dd5685b9329d/README.md) 和 [上游算法](https://github.com/ubisoft/ubisoft-laforge-aqm/blob/d59948541b4ed438903711250ec9dd5685b9329d/python/aqm/algos/aqm.py#L801-L1199)。', '']
    return '\n'.join(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    calibration = {body: read(root / 'keypoints' / body / 'calibration.json') for body in BODIES}
    preflight = {body: verify_preflight(root, body, args.baseline) for body in BODIES}
    rows, inputs, pairing, graphs = [], {}, {}, {}
    for body in BODIES:
        for method in METHODS:
            name = f'{body}/{method}'
            pairs, inputs[name], pairing[name], graphs[name] = audit_cell(
                root, body, method, calibration[body], args.baseline)
            rows.extend(pairs)
    if len(rows) != 450:
        raise ValueError('The formal matrix must contain 450 paired episodes')
    fields = dict(overall=(), by_body=('body',), by_policy=('method',), by_task=('task',),
                  by_cell=('body', 'method'), by_cell_task=('body', 'method', 'task'))
    data = dict(baseline_slurm_job='8095', baseline=str(args.baseline), source=str(SOURCE),
                artifact_root=str(root), episodes_per_arm=len(rows), aqm_rollouts=2*len(rows),
                tests=(root / 'unit-tests.log').read_text(), inputs=inputs,
                runtime={s: read(root / f'{s}-runtime.json')
                         for s in ('calibration', 'preflight', 'evaluation')},
                calibration=calibration, preflight=preflight, pairing=pairing, port_graphs=graphs,
                results={scope: grouped(rows, keys) for scope, keys in fields.items()})
    write(root / 'comparison.json', data)
    report = root / 'comparison.md'
    temp = report.with_suffix('.md.tmp')
    temp.write_text(markdown(data), encoding='utf-8')
    temp.replace(report)


if __name__ == '__main__':
    main()

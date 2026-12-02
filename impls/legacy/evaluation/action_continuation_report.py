"""Offline fit and paired physical outcomes across direct-action training checkpoints."""
import os
from pathlib import Path

import numpy as np

from impls.legacy.evaluation.point_ant_report import paired, score, write_csv
from impls.runtime.artifacts import read, sha, write

SEEDS = (0, 1, 2)
STEPS = (10000, 30000, 100000, 300000)
TEACHER = 'EXACT_G4'
ARMS = ('ACTION_30000', 'ACTION_100000', 'ACTION_300000', TEACHER)
NAMES = dict(zip(ARMS, ('3 万步', '10 万步', '30 万步', '精确 4 米教师')))
CONTRASTS = ((ARMS[2], ARMS[0]), (TEACHER, ARMS[2]), (ARMS[1], ARMS[0]), (ARMS[2], ARMS[1]))
FIT_KEYS = ('training_action_l2', 'validation_action_l2', 'training_raw_mse', 'validation_raw_mse')


def fit_records(root, parent):
    fits, curves = [], []
    for seed in SEEDS:
        folder = root/'ant/students'/f'coghp__s{seed}'
        fit = read(folder/'fit.json')
        summary = read(folder/'summary.json')
        if summary['new_updates'] != 270000:
            raise ValueError(f'Wrong update count for seed {seed}')
        for step in STEPS:
            row = fit[str(step)]
            source = parent if step <= 30000 else root
            path = source/'ant/students'/f'coghp__s{seed}'/f'checkpoint_{step}.pkl'
            side = read(path.with_suffix('.json'))
            if (sha(path), side['seed'], side['steps']) != (row['checkpoint_sha256'], seed, step):
                raise ValueError(f'Checkpoint/fit identity mismatch for {path}')
            if side['sha256'] != row['checkpoint_sha256']:
                raise ValueError(f'Checkpoint sidecar hash mismatch for {path}')
            line = dict(seed=seed, step=step, checkpoint=os.path.relpath(path, root),
                        sha256=row['checkpoint_sha256'], **{k:row[k] for k in FIT_KEYS})
            for k in FIT_KEYS:
                if not np.isclose(line[k],side['metrics'][k],atol=2e-6,rtol=1e-5):
                    raise ValueError(f'Checkpoint metrics differ for {path}, {k}')
            for split in ('training','validation'):
                dims = np.array(row[f'{split}_raw_mse_per_dim'],np.float64)
                if dims.shape != (8,) or not np.isclose(dims.mean(),row[f'{split}_raw_mse'],atol=1e-6):
                    raise ValueError('Component MSE disagrees with total MSE')
                line.update({f'{split}_mse_a{i+1}':float(x) for i,x in enumerate(dims)})
            fits.append(line)
        curve = read(folder/'curve.json')
        for step in range(30000,300001,10000):
            row = curve[str(step)]
            curves.append(dict(seed=seed,step=step,**{k:row[k] for k in FIT_KEYS}))
    return fits, curves


def rollout_records(root, inventory, fits):
    bank = read(root/'episode_allocation.json')['ant']
    checkpoints = {(f['seed'],f['step']):f['sha256'] for f in fits}
    ledgers, episodes = [], []
    data = {arm:{k:np.zeros((3,5,20)) for k in ('success','progress','first_l2')} for arm in ARMS}
    for seed in SEEDS:
        cohort_path = root/'cohorts/ant'/f's{seed}.json'
        cohort = read(cohort_path)
        allocation = bank[str(seed)]
        ids = [(r['task'],r['episode']) for r in allocation]
        if len(cohort)!=100 or len(ids)!=100 or len(set(ids))!=100:
            raise ValueError('Invalid cohort size')
        if [r['task'] for r in allocation] != np.repeat(range(1,6),20).tolist():
            raise ValueError('Unbalanced tasks')
        teacher = next(r for r in inventory if r['seed']==seed and r['method']=='coghp' and
                       r['env']=='antmaze-giant-navigate-v0')
        first = {}
        for arm in (TEACHER, *ARMS[:-1]):
            res_path = root/'evaluations/ant/coghp'/f's{seed}'/arm/'result.json'
            res = read(res_path)
            step = 1000000 if arm==TEACHER else int(arm.split('_')[1])
            weight = teacher['checkpoint_sha256'] if arm==TEACHER else checkpoints[seed,step]
            if (res['loaded_checkpoint_step'],res['loaded_checkpoint_sha256'])!=(step,weight) or sha(res['loaded_checkpoint_path'])!=weight:
                raise ValueError(f'Wrong checkpoint loaded in {res_path}')
            records_path = root/res['records']
            trace = root/res['trajectory']
            if (sha(records_path), sha(trace), sha(cohort_path)) != (
                    res['records_sha256'],res['trajectory_sha256'],res['cohort_sha256']):
                raise ValueError(f'Ledger or trajectory changed for {res_path}')
            records = read(records_path)
            if len(records)!=100 or res['episodes']!=100 or res['successes']!=sum(r['success'] for r in records):
                raise ValueError(f'Wrong outcome count in {res_path}')
            with np.load(trace,allow_pickle=False) as z:
                actions, offsets = z['actions'],z['action_offsets']
                first[arm]=actions[offsets[:-1]].astype(np.float64)
                if (len(offsets)!=101 or offsets[0]!=0 or offsets[-1]!=len(actions)
                    or not np.array_equal(np.diff(offsets),[r['steps'] for r in records])):
                    raise ValueError(f'Invalid action offsets for {arm}')
            if not np.array_equal(first[arm], [r['first_action'] for r in records]):
                raise ValueError('Logged first action differs from physical rollout')
            distances = np.linalg.norm(first[arm]-first[TEACHER],axis=-1)
            for i,(rec,physics,job) in enumerate(zip(records,cohort,allocation)):
                if any(rec[k]!=job[k] or physics[k]!=job[k] for k in ('task','episode','env_seed','actor_seed')):
                    raise ValueError('Mismatched RNG/task/episode')
                if (rec['paired_physics_sha256']!=physics['integration_sha256'] or rec['goal']!=physics['goal']
                    or not np.array_equal(rec['initial_state'], np.asarray(physics['initial_state'],np.float32))):
                    raise ValueError('Mismatched reset state or goal')
                progress = rec['initial_grid_distance']-rec['final_grid_distance']
                if progress!=rec['maze_progress_cells'] or not np.isfinite(progress):
                    raise ValueError('BFS diagnostics do not reproduce net progress')
                ep = dict(seed=seed,arm=arm,**job,success=int(rec['success']),steps=rec['steps'],
                          start_cells=rec['initial_grid_distance'],end_cells=rec['final_grid_distance'],
                          progress_cells=progress,first_action_l2=float(distances[i]),
                          reset_sha256=rec['paired_physics_sha256'])
                episodes.append(ep)
                for k,v in [('success',ep['success']),('progress',progress),('first_l2',distances[i])]:
                    data[arm][k][seed].flat[i]=v
            ledgers.append(dict(seed=seed,arm=arm,loaded_step=step,weight_sha256=weight,
                                checkpoint=os.path.relpath(res['loaded_checkpoint_path'],root),
                                result=os.path.relpath(res_path,root),records=res['records'],
                                records_sha256=res['records_sha256'],trajectory=os.path.relpath(trace,root),
                                trajectory_sha256=res['trajectory_sha256'],cohort_sha256=res['cohort_sha256']))
    return data,episodes,ledgers


def strata():
    yield '合计',slice(None),slice(None)
    for s in SEEDS:
        yield f'seed {s}',slice(s,s+1),slice(None)
    for t in range(5):
        yield f'任务 {t+1}',slice(None),slice(t,t+1)
    for s in SEEDS:
        for t in range(5):
            yield f'seed {s} 任务 {t+1}',slice(s,s+1),slice(t,t+1)


def summarize(data, cfg):
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    draws = rng.integers(20,size=(3,5,cfg['bootstrap_replicates'],20),dtype=np.int32)
    scores,contrasts=[],[]
    for group,ss,tt in strata():
        for arm in ARMS:
            d=data[arm]
            scores.append(dict(group=group,arm=arm,**score(d['success'][ss,tt]),
                               mean_first_action_l2=float(np.mean(d['first_l2'][ss,tt])),
                               mean_progress_cells=float(np.mean(d['progress'][ss,tt]))))
        for left,right in CONTRASTS:
            cmp=paired(data[left]['success'][ss,tt],data[right]['success'][ss,tt],draws[ss,tt])
            contrasts.append(dict(group=group,left=left,right=right,delta_pp=cmp['delta_pp'],
                                  lower_pp=cmp['ci95_pp'][0],upper_pp=cmp['ci95_pp'][1],
                                  rescued=cmp['rescued'],harmed=cmp['harmed']))
    return scores,contrasts


def fit_table(fits):
    fields = [*FIT_KEYS,*(f'{split}_mse_a{i+1}' for split in ('training','validation') for i in range(8))]
    return {step:{k:np.mean([f[k] for f in fits if f['step']==step]) for k in fields} for step in STEPS}


def format_interval(row):
    return f"{row['delta_pp']:+.2f} [{row['lower_pp']:+.2f}, {row['upper_pp']:+.2f}]"


def render(root, cfg, fits, curves, scores, contrasts):
    by_group={(r['group'],r['arm']):r for r in scores}
    comparisons={(r['group'],r['left'],r['right']):r for r in contrasts}
    primary=comparisons['合计',ARMS[2],ARMS[0]]
    gap=comparisons['合计',TEACHER,ARMS[2]]
    f=fit_table(fits)
    doc=['# AntMaze-Giant-Navigate 上 CoGHP 动作学生的续训结果','']
    gain=primary['delta_pp']
    change=('增加' if gain>0 else '减少')+f'了 **{abs(gain):.2f} 个百分点**' if gain!=0 else '持平，**变化 0.00 个百分点**'
    remaining = f"比同批精确 4 米图教师低 **{gap['delta_pp']:.2f} 个百分点**" if gap['delta_pp']>=0 else f"超过同批精确图教师 **{-gap['delta_pp']:.2f} 个百分点**"
    doc.append(f"累计训练从 3 万步增加到 30 万步后，闭环成功率{change}，配对 95% 区间为 [{primary['lower_pp']:+.2f}, {primary['upper_pp']:+.2f}] 个百分点。30 万步学生{remaining}。")
    doc.extend(['',f"三个种子的完整验证集动作 L2 均值从 {f[30000]['validation_action_l2']:.4f} 变为 {f[300000]['validation_action_l2']:.4f}。在相同评估起点，30 万步学生有 {primary['rescued']} 个回合成功而 3 万步失败，另有 {primary['harmed']} 个回合由成功转为失败。",'',
                '## 配对闭环表现','',
                '| 条件 | 成功 / 回合 | 成功率 | 起点动作距教师的平均 L2 | 每回合平均净推进（格） |',
                '|---|---:|---:|---:|---:|'])
    for arm in ARMS:
        x=by_group['合计',arm]
        doc.append(f"| {NAMES[arm]} | {x['successes']}/{x['episodes']} | {x['percent']:.2f}% | {x['mean_first_action_l2']:.4f} | {x['mean_progress_cells']:.2f} |")
    doc.extend(['','起点动作 L2 比较同一环境与动作随机流下两种系统实际执行的第一个 8 维动作。净推进是初始格到终点的迷宫四邻域最短格数减去结束格到终点的最短格数，负数表示结束时离目标更远。成功使用官方 XY 半径 0.5 米，时限为 1,000 步。',
                '','| 配对组 | 3 万步 | 10 万步 | 30 万步 | 精确教师 | 30 万步减 3 万步（百分点，95% 区间） |',
                '|---|---:|---:|---:|---:|---:|'])
    for group,_,_ in list(strata())[:9]:
        vals=[by_group[group,a] for a in ARMS]
        cells=[f"{v['successes']}/{v['episodes']}" for v in vals]
        doc.append('| '+' | '.join([group,*cells,format_interval(comparisons[group,ARMS[2],ARMS[0]])])+' |')
    doc.extend(['','| 对比 | 配对差（百分点，95% 区间） |','|---|---:|'])
    for a,b in CONTRASTS:
        doc.append(f'| {NAMES[a]} 减 {NAMES[b]} | {format_interval(comparisons["合计",a,b])} |')
    allocation = read(root/'episode_allocation.json')['ant']['0']
    eps = sorted({r['episode'] for r in allocation})
    doc.extend(['',f"每个学生沿用对应 seed 的冻结 CoGHP 教师。每个 seed 在任务 1 至 5 各评估 20 个新回合，编号 {eps[0]}–{eps[-1]}。四个条件共 1,200 个正式回合。各条件配对使用相同的初始物理状态、终点和环境及动作随机流。区间在每个固定 seed × 任务内对配对回合有放回重抽 10,000 次，取 2.5% 与 97.5% 分位数，条件于本次三个模型。主要比较为 30 万步减 3 万步。",'',
                '逐 seed × 任务 × 条件的成功数、动作与净推进，以及每个组合的配对差见[分组结果](analysis/closed_loop.csv)和[配对区间](analysis/contrasts.csv)。每个回合的初末距离、成败与首步动作差见[逐回合表](analysis/episodes.csv)。',
                '','## 离线拟合','',
                '| 累计更新 | 训练动作 L2 | 验证动作 L2 | 训练 MSE | 验证 MSE |',
                '|---:|---:|---:|---:|---:|'])
    for step in STEPS:
        doc.append('| '+f'{step:,}'+' | '+' | '.join(f'{f[step][k]:.6f}' for k in FIT_KEYS)+' |')
    doc.extend(['','每格先在各 seed 的 50 万条训练或 2 万条验证查询上计算，再对三个种子等权平均。L2 使用剪裁后的部署动作，MSE 使用原始网络输出与教师动作的平方差，对样本和 8 个动作分量取均值。1 万步和 3 万步沿用父运行拟合记录，1 万步检查点仅做离线比较。',
                '','| 更新 | 划分 | 动作 1 | 动作 2 | 动作 3 | 动作 4 | 动作 5 | 动作 6 | 动作 7 | 动作 8 |',
                '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for step in STEPS:
        for split,title in [('training','训练 MSE'),('validation','验证 MSE')]:
            values=[f"{f[step][f'{split}_mse_a{i+1}']:.5f}" for i in range(8)]
            doc.append('| '+' | '.join([f'{step:,}',title,*values])+' |')
    doc.extend(['','### 固定样本上的拟合轨迹','',
                '每个种子在相同的 2,048 条训练查询、2,048 条验证查询上跟踪。下表在种子间等权平均。',
                '','| 累计步数 | 训练动作 L2 | 验证动作 L2 | 训练 MSE | 验证 MSE |',
                '|---:|---:|---:|---:|---:|'])
    for step in (30000,100000,200000,250000,290000,300000):
        observations=[row for row in curves if row['step']==step]
        means=[np.mean([row[k] for row in observations]) for k in FIT_KEYS]
        doc.append('| '+f'{step:,} | '+' | '.join(f'{m:.6f}' for m in means)+' |')
    probe=lambda step: np.mean([r['validation_action_l2'] for r in curves if r['step']==step])
    doc.extend(['',f'在固定的 2,048 条验证样本上，25 万、29 万和 30 万步的平均动作 L2 依次为 {probe(250000):.4f}、{probe(290000):.4f} 和 {probe(300000):.4f}。末段的固定样本数值描述实际训练轨迹，闭环结论限于已测的训练预算。逐种子的完整拟合指标与分维 MSE 见[检查点拟合表](analysis/fit.csv)，每隔 1 万步的同样本训练与验证误差见[固定样本曲线](analysis/curve.csv)。',
                '', '## 复核入口','',f'运行根为 `{root}`。父运行为 `{cfg["parent_root"]}`。三个学生均恢复原 3 万步学生的参数、Adam 状态与 minibatch 随机流，分别新增 270,000 次更新，合计 810,000 次。原始查询行序、归一化、冻结教师及动作标签、三层 256 单元 GELU 网络、MSE、Adam 学习率 0.0003 及 batch 256 沿用父运行设置。',
                '', '每个 seed 的 1 万和 3 万步权重保存在父运行的 `ant/students/coghp__s{seed}/`，10 万和 30 万步权重在本运行同名目录。检查点文件名为 `checkpoint_{累计步数}.pkl`。各实际加载步数、SHA-256、逐回合 JSON 和完整轨迹的路径见[评估来源清单](analysis/evaluations.csv)。离线拟合表也逐一列出 12 个学生检查点的路径及 SHA-256。', ''])
    return '\n'.join(doc)


def report(root):
    root=Path(root).resolve()
    cfg=read(root/'config.json')
    if cfg['bootstrap_seed']!=2026112002 or cfg['bootstrap_replicates']!=10000:
        raise ValueError('Bootstrap parameters differ from the registered protocol')
    fits,curves=fit_records(root,Path(cfg['parent_root']))
    data,episodes,ledgers=rollout_records(root,read(root/'inventory.json')['selected'],fits)
    scores,contrasts=summarize(data,cfg)
    dest=root/'analysis'
    dest.mkdir(exist_ok=True)
    for name,rows in [('fit',fits),('curve',curves),('evaluations',ledgers),('episodes',episodes),('closed_loop',scores),('contrasts',contrasts)]:
        write_csv(dest/(name+'.csv'),rows)
    result=dict(episodes=len(episodes),new_updates=810000,formal_conditions=len(ledgers),
                by_arm=scores[:4],contrasts=contrasts[:4],report='FINDINGS.md')
    write(dest/'summary.json',result)
    tmp=root/'FINDINGS.md.tmp'
    tmp.write_text(render(root,cfg,fits,curves,scores,contrasts))
    tmp.replace(root/'FINDINGS.md')
    return result

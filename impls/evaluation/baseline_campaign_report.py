"""Aggregate verified native-policy rollouts for scaled Giant tasks and Stitch comparisons."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from impls.evaluation.point_ant_report import write_csv
from impls.utils.baseline_support import read, sha, write

BODIES = ('point', 'ant', 'humanoid')
CUSTOM = ('half_medium', 'medium', 'large')
DISTANCES = {'half_medium': {12: 20, 16: 20, 20: 60}, 'medium': {24: 20, 32: 20, 40: 60},
             'large': {48: 20, 56: 20, 60: 40, 76: 20}}
CAP_SECONDS = {'half_medium': 35., 'medium': 70., 'large': 90., 'official': 100.}
DIRECTED = ('init_ij', 'goal_ij')
PHYSICS = ('env_seed', 'actor_seed', 'paired_physics_sha256', 'initial_state', 'goal', 'physical_goal')


def inventory(root):
    return read(root/'inventory.json')['selected']


def body_of(record):
    return record['env'].split('maze-')[0]


def key_for(row, bank):
    if bank == 'official':
        return int(row['task']), int(row['episode'])
    return tuple(row['init_ij']), tuple(row['goal_ij'])


@dataclass
class Evaluation:
    root: Path
    record: dict
    bank: str
    result: dict
    summary: dict
    rows: list
    keys: list

    @property
    def success(self):
        return np.array([r['success'] for r in self.rows], dtype=bool)

    @property
    def steps(self):
        return np.array([r['steps'] for r in self.rows], dtype=int)

    @property
    def dt(self):
        return float(self.summary['step_seconds'])


@lru_cache(maxsize=256)
def checked_weight(path,size,mtime):
    return sha(path)


def load_evaluation(root, record, bank):
    """Read the committed attempt only; verify model, controller protocol, counts and pairing keys."""
    base = root/'evaluations'/record['id']/bank
    result = read(base/'result.json')
    ledger = root/result['records']
    if result['model_id'] != record['id'] or result['checkpoint_step'] != 1000000:
        raise ValueError(f'Wrong model or step at {base}')
    p = Path(result['checkpoint']).resolve()
    stat = p.stat()
    if (checked_weight(p, stat.st_size, stat.st_mtime_ns) != record['checkpoint_sha256'] or
            result['checkpoint_sha256'] != record['checkpoint_sha256'] or sha(ledger) != result['records_sha256']):
        raise ValueError(f'Weights or episode ledger have changed at {base}')
    attempt=base/result['attempt']
    summary_file=root/result['summary']
    if (ledger.parent.resolve()!=attempt.resolve() or summary_file.parent.resolve()!=attempt.resolve() or
        sha(summary_file)!=result['summary_sha256'] or
        result['protocol_sha256']!=sha(root/'protocol.json') or result['scope']!=bank):
        raise ValueError(f'Canonical commit or protocol differs at {base}')
    summary=read(summary_file)
    if summary['preflight'] or summary['flags_sha256']!=record['flags_sha256'] or summary['source_signature']!=record['source_signature']:
        raise ValueError(f'Wrong source, flags or preflight status at {base}')
    if (summary['temperature']!=0 or summary['policy_interface']!='native complete sample_actions at temperature 0'
        or summary['radius']!=(1.0 if body_of(record)=='point' else .5)):
        raise ValueError(f'Changed policy or success interface for {base}')
    for k in ('records_sha256', 'checkpoint_sha256', 'protocol_sha256', 'episodes','successes'):
        if summary[k] != result[k]:
            raise ValueError(f'{k} differs between receipt and summary at {base}')
    if (summary['dataset'],summary['seed'],summary['method'],summary['bank_kind']) != (
            record['env'],record['seed'],record['method'],bank):
        raise ValueError(f'Dataset, seed, method or bank mismatch at {base}')
    dt = .025 if body_of(record)=='humanoid' else .1
    cap = round(CAP_SECONDS[bank]/dt)
    if not np.isclose(summary['step_seconds'],dt) or summary['max_episode_steps'] != cap:
        raise ValueError(f'Wrong control period or time limit at {base}')
    raw_rows=read(ledger)
    trace=ledger.parent/summary['trajectory']
    if sha(trace)!=summary['trajectory_sha256']:
        raise ValueError(f'Trace fingerprint mismatch for {base}')
    # Evaluate success at any smaller cap by auditing the first true physical hit in each trace.
    with np.load(trace,allow_pickle=False) as z:
        xy=z['physical_xy']
        offsets=z['observation_offsets']
        action_offsets=z['action_offsets']
    if (len(offsets)!=len(raw_rows)+1 or offsets[0]!=0 or offsets[-1]!=len(xy) or
        not np.array_equal(np.diff(offsets),np.diff(action_offsets)+1)):
        raise ValueError(f'Invalid trace offsets for {base}')
    for i,row in enumerate(raw_rows):
        path=xy[offsets[i]+1:offsets[i+1]]
        hit=np.flatnonzero(np.linalg.norm(path-np.asarray(row['physical_goal']),axis=1)<=summary['radius'])
        first_hit=int(hit[0]+1) if len(hit) else None
        if (not np.isfinite(path).all() or len(path)!=row['steps'] or bool(len(hit))!=row['success'] or
                row['first_hit_step']!=first_hit or (first_hit is not None and first_hit!=len(path)) or
                (not len(hit) and row['steps']!=cap)):
            raise ValueError(f'Physical success, first hit or timeout failed at {base} row {i}')
    rows = sorted(raw_rows, key=lambda r:key_for(r,bank))
    keys = [key_for(r,bank) for r in rows]
    if (len(rows) != 100 or len(set(keys)) != 100 or result['episodes'] != len(rows) or
            sum(bool(r['success']) for r in rows) != result['successes']):
        raise ValueError(f'Incomplete physical denominator or inconsistent outcomes at {base}')
    if bank == 'official':
        if Counter(r['task'] for r in rows) != {i:20 for i in range(1,6)}:
            raise ValueError(f'Unequal official task replication at {base}')
    elif Counter(r['grid_distance_m'] for r in rows) != DISTANCES[bank]:
        raise ValueError(f'Distance strata differ from the registered task bank at {base}')
    for r in rows:
        if not 1 <= r['steps'] <= cap or any(k not in r for k in PHYSICS):
            raise ValueError(f'Invalid episode outcome or reset identity at {base}')
    return Evaluation(root,record,bank,result,summary,rows,keys)


def check_pairing(evals, match_reset):
    first=evals[0]
    for ev in evals[1:]:
        if first.bank != ev.bank or first.keys!=ev.keys or first.summary['bank_sha256']!=ev.summary['bank_sha256']:
            raise ValueError('Tasks or bank fingerprints differ across compared policies')
        if match_reset:
            if first.summary['cohort_sha256'] != ev.summary['cohort_sha256']:
                raise ValueError('Different reset cohorts for matched data comparison')
            for a,b in zip(first.rows,ev.rows):
                if any(a[k]!=b[k] for k in PHYSICS):
                    raise ValueError(f"Reset or random stream differs at task {a['task']}")


def navigate_models(root):
    records=[r for r in inventory(root) if r['env'].endswith('-giant-navigate-v0')]
    cfg=read(root/'config.json')
    grouped=defaultdict(list)
    for record in records:
        grouped[body_of(record),record['method']].append(record)
    if set(grouped)!={(b,m) for b in BODIES for m in cfg['methods']} or len(grouped)!=27:
        raise ValueError('Expected a complete 3 body × 9 method Navigate inventory')
    for key,rows in grouped.items():
        rows.sort(key=lambda r:r['seed'])
        if [r['seed'] for r in rows]!=[0,1,2]:
            raise ValueError(f'Missing or repeated Navigate seed for {key}')
    return grouped


def choose_scales(root):
    root=Path(root)
    rows=[]; assignment={}; references={}
    for (body,method),models in navigate_models(root).items():
        runs=[load_evaluation(root,m,'medium') for m in models]
        for ev in runs:
            verify_context(ev,root)
        check_pairing([references.setdefault(body,runs[0]),*runs],match_reset=True)
        successes=[ev.result['successes'] for ev in runs]
        promoted=sum(successes)>=270 and min(successes)>=80
        target='large' if promoted else 'half_medium'
        rows.append(dict(body=body,method=method,successes_by_seed=successes,episodes_by_seed=[100]*3,
                         medium_mean_percent=sum(successes)/3,medium_min_percent=min(successes),
                         decisions_from_records=[r.result['records_sha256'] for r in runs],next_bank=target))
        assignment.update({m['id']:target for m in models})
    path=root/'scale_decision.json'
    decision=dict(method='all 3 fixed seeds to large if >=270/300 combined and >=80/100 for every seed; otherwise half_medium',
                  completed_medium_episodes=8100,groups=rows,assignment=assignment)
    if path.is_file() and read(path)!=decision:
        raise ValueError('Saved scale gate disagrees with registered Medium records')
    if not path.exists():write(path,decision)
    return assignment


def task_draws(evaluation, cfg, *, stream=0):
    """Draw directed pairs jointly across model seeds, or episodes independently within an official task."""
    rng=np.random.default_rng(np.random.SeedSequence([cfg['bootstrap_seed'],stream]))
    n=cfg.get('bootstrap_replicates',10000)
    if evaluation.bank!='official':
        return rng.integers(0,len(evaluation.rows),size=(n,len(evaluation.rows)),dtype=np.int32)
    task_ids=np.array([row['task'] for row in evaluation.rows])
    resampled=[]
    for task in range(1,6):
        indices=np.flatnonzero(task_ids==task)
        resampled.append(indices[rng.integers(len(indices),size=(n,len(indices)),dtype=np.int32)])
    return np.concatenate(resampled,axis=1)


def ci(values):
    return np.quantile(values,[.025,.975]).tolist()


def boot_means(values,draws):
    # An outcome for each directed pair averages its three fixed model seeds first.
    pair_means=np.mean(values,axis=0)
    return pair_means[draws].mean(axis=1)


def outcome_table(body,method,cohort,bank,evals,cut_seconds=None,mask=None):
    rows=[r for ev in evals for r in ev.rows]
    steps=np.concatenate([ev.steps for ev in evals])
    success=np.concatenate([ev.success for ev in evals])
    dt=evals[0].dt
    native_cap=int(evals[0].summary['max_episode_steps'])
    cap=native_cap if cut_seconds is None else int(round(cut_seconds/dt))
    if cap>native_cap:
        raise ValueError('A common-time cut cannot exceed the observed horizon')
    select=np.ones(len(rows),bool) if mask is None else np.asarray(mask,bool)
    steps=steps[select];success=success[select]
    early=(~success)&(steps<cap)
    observed=success&(steps<=cap)
    hit_steps=steps[observed]
    return dict(body=body,method=method,cohort=cohort,bank=bank,cap_steps=cap,cap_seconds=cap*dt,
                successes=int(observed.sum()),episodes=len(success),percent=observed.mean()*100,
                timeout_count=int(np.sum(~observed&~early)),early_failures=int(early.sum()),
                first_hit_step_mean=hit_steps.mean() if hit_steps.size else None,
                first_hit_step_median=np.median(hit_steps) if hit_steps.size else None,
                first_hit_step_p90=np.quantile(hit_steps,.9) if hit_steps.size else None,
                first_hit_seconds_mean=dt*hit_steps.mean() if hit_steps.size else None,
                first_hit_seconds_median=dt*np.median(hit_steps) if hit_steps.size else None,
                first_hit_seconds_p90=dt*np.quantile(hit_steps,.9) if hit_steps.size else None)


def by_geometry(evals):
    rows=[r for ev in evals for r in ev.rows]
    scheme=dict(grid_distance_m=lambda x:x, straight_distance_m=lambda x: '0–16' if x<=16 else ('16–32' if x<=32 else '>32'),
                detour_ratio=lambda x: '1–1.25' if x<=1.25 else ('1.25–2' if x<=2 else '>2'),
                turn_count=lambda x:str(x), junction_count=lambda x:str(x),
                first_direction=lambda x:str(x), heading_deg=lambda x:str(int(np.floor((x+22.5)/45)%8)*45))
    if evals[0].bank=='official':scheme['task']=lambda x:str(x)
    for field,to_bin in scheme.items():
        # Some geometry is only defined for custom banks.
        if field not in rows[0]:continue
        bins=np.array([str(to_bin(row[field])) for row in rows])
        for value in np.unique(bins):
            yield field,value,bins==value


def write_episode_index(evaluations):
    out=[]
    for ev in evaluations:
        r=ev.result
        out.append(dict(body=body_of(ev.record),dataset=ev.record['env'],method=ev.record['method'],
                        seed=ev.record['seed'],model_id=ev.record['id'],bank=ev.bank,checkpoint=str(r['checkpoint']),
                        checkpoint_sha256=r['checkpoint_sha256'],bank_sha256=ev.summary['bank_sha256'],
                        cohort_sha256=ev.summary['cohort_sha256'],protocol_sha256=r['protocol_sha256'],
                        records=str((ev.root/r['records']).resolve()),records_sha256=r['records_sha256'],
                        trajectory_sha256=ev.summary['trajectory_sha256'],successes=r['successes'],episodes=r['episodes']))
    return out


def local_root(root):
    cfg=read(root/'config.json')
    local=Path(cfg.get('local_root',root))
    if local.is_absolute():return local
    return root.parent/local.name


@lru_cache(maxsize=24)
def registered_cohort(bank_root, bank, body, bank_hash, cohort_hash):
    manifest=bank_root/('official_bank.json' if bank=='official' else 'task_bank.json')
    if sha(manifest)!=bank_hash:
        raise ValueError(f'Bank hash mismatch at {manifest}')
    meta=read(manifest)['cohorts'][f'{body}maze/{bank}']
    path=bank_root/meta['file']
    if meta['sha256']!=cohort_hash or sha(path)!=cohort_hash or sha(path.with_suffix('.npz'))!=meta['physics_sha256']:
        raise ValueError(f'Reset snapshot differs from registered cohort at {path}')
    return {key_for(r,bank):r for r in read(path)}


def verify_context(ev,bank_root):
    cohort=registered_cohort(bank_root,ev.bank,body_of(ev.record),ev.summary['bank_sha256'],ev.summary['cohort_sha256'])
    for key,r in zip(ev.keys,ev.rows):
        c=cohort[key]
        if (c['integration_sha256']!=r['paired_physics_sha256'] or
            any(c[k]!=r[k] for k in ('env_seed','actor_seed','task','episode','goal','physical_goal',*DIRECTED)) or
            not np.array_equal(np.array(c['initial_state'],np.float32), np.array(r['initial_state'],np.float32))):
            raise ValueError(f'Reset/RNG mismatch at {ev.record["id"]}/{ev.bank}/{key}')
        for k in ('grid_distance_m','detour_ratio','straight_distance_m','turn_count','heading_deg','first_direction','junction_count'):
            if k in r and c[k]!=r[k]:
                raise ValueError(f'Geometric metadata differs at {key} for {k}')


def joined_rates(evals, cutoff=None):
    ok=np.stack([x.success for x in evals])
    if cutoff is not None:
        time=np.stack([x.steps for x in evals])*evals[0].dt
        ok &= time<=cutoff+1e-10
    return ok


def aggregate_set(tables,body,method,cohort,bank,evals,cfg):
    check_pairing(evals,match_reset=True)
    for ev in evals:
        row=outcome_table(body,method,cohort,bank,[ev])
        tables['by_seed'].append(dict(seed=ev.record['seed'],**row))
    stats=outcome_table(body,method,cohort,bank,evals)
    boot=task_draws(evals[0],cfg)
    bounds=ci(100*boot_means(joined_rates(evals),boot))
    stats.update(ci_low=bounds[0],ci_high=bounds[1])
    tables['task_scales'].append(stats)
    for field,value,mask in by_geometry(evals):
        row=outcome_table(body,method,cohort,bank,evals,mask=mask)
        tables['strata'].append(dict(stratum=field,value=value,**row))
    return stats


def x100_interval(vals):
    return f"[{vals[0]:.1f}, {vals[1]:.1f}]"


def count_text(stat):
    return f"{stat['successes']}/{stat['episodes']} ({stat['percent']:.1f}%)"


def finish(root,doc,tables,ledger,summary):
    dest=root/'analysis'
    dest.mkdir(exist_ok=True)
    for name,rows in tables.items():
        if not rows:raise ValueError(f'Missing planned rows for {name}')
        write_csv(dest/f'{name}.csv',rows)
    write_csv(dest/'result_sources.csv',write_episode_index(ledger))
    write(dest/'summary.json',summary)
    tmp=root/'FINDINGS.md.tmp';tmp.write_text('\n'.join(doc)+'\n');tmp.replace(root/'FINDINGS.md')
    return summary


def scale_report(root,cfg):
    selected=choose_scales(root)
    grouped=navigate_models(root)
    ledger=[]
    refs={}
    tables={k:[] for k in ('task_scales','by_seed','strata','common_time')}
    doc=['# Giant-Navigate 原生策略的任务尺度','',
         '每个方法、身体和尺度的分母为三个冻结训练 seed 各 100 个有向格对。每组依据 Medium 的三个种子成绩选择相邻档。',
         '', '| 身体 | 方法 | Medium 成功 / 回合 | Medium 三 seed 命中数（各 /100） | 追加档 | 追加档成功 / 回合 |',
         '|---|---|---:|---|---|---:|']
    gate=read(root/'scale_decision.json')
    for (body,method),models in grouped.items():
        adjacent=selected[models[0]['id']]
        groups={bank:[load_evaluation(root,m,bank) for m in models] for bank in ('medium',adjacent)}
        stats={}
        for bank,evals in groups.items():
            for ev in evals:
                verify_context(ev,root)
            reference=refs.setdefault((body,bank),evals[0])
            check_pairing([reference,*evals],match_reset=True)
            ledger.extend(evals)
            stats[bank]=aggregate_set(tables,body,method,'navigate',bank,evals,cfg)
        full=groups['medium'];other=groups[adjacent]
        cut=min(CAP_SECONDS['medium'],CAP_SECONDS[adjacent])
        shorter={bank:joined_rates(evals,cut) for bank,evals in groups.items()}
        # Banks have distinct directed pairs; seed averages remain coupled within each draw.
        boot={bank:boot_means(shorter[bank],task_draws(evals[0],cfg,stream=CUSTOM.index(bank)))
              for bank,evals in groups.items()}
        difference=(shorter[adjacent].mean()-shorter['medium'].mean())*100
        low,high=ci((boot[adjacent]-boot['medium'])*100)
        trunc_med=outcome_table(body,method,'navigate','medium',full,cut)
        trunc_adj=outcome_table(body,method,'navigate',adjacent,other,cut)
        tables['common_time'].append(dict(body=body,method=method,adjacent=adjacent,time_seconds=cut,
            control_steps=trunc_med['cap_steps'],medium_successes=trunc_med['successes'],medium_episodes=trunc_med['episodes'],
            adjacent_successes=trunc_adj['successes'],adjacent_episodes=trunc_adj['episodes'],adjacent_minus_medium_pp=difference,
            lo_pp=low,hi_pp=high))
        seed_counts=' / '.join(str(x.result['successes']) for x in full)
        doc.append(f"| {body.capitalize()} | {method.upper()} | {count_text(stats['medium'])} | {seed_counts} | {adjacent} | {count_text(stats[adjacent])} |")
    weights={ev.result['checkpoint_sha256'] for ev in ledger}
    if len(ledger)!=162 or len(weights)!=81 or sum(r.result['episodes'] for r in ledger)!=16200:
        raise ValueError('Scale matrix did not cover 81 distinct weights and 16,200 rollouts')
    promoted=sum(r['next_bank']=='large' for r in gate['groups'])
    doc.extend(['',f'27 组中 {promoted} 组进入 Large，{27-promoted} 组进入半 Medium。预登记门槛为三个 seed 总计至少 270/300，且每个 seed 至少 80/100。两阶段分别评估 8,100 回合，合计 16,200 回合。','',
         '## 共同物理时限下的相邻档比较','',
         '| 身体 | 方法 | 追加档 | 共同秒数 | Medium 命中数 / 300 | 追加档命中数 / 300 | 追加档 − Medium，百分点 [95% 区间] |',
         '|---|---|---|---:|---:|---:|---:|'])
    for r in tables['common_time']:
        doc.append(f"| {r['body'].capitalize()} | {r['method'].upper()} | {r['adjacent']} | {r['time_seconds']:.0f} | {r['medium_successes']} | {r['adjacent_successes']} | {r['adjacent_minus_medium_pp']:+.1f} {x100_interval([r['lo_pp'],r['hi_pp']])} |")
    doc.extend(['','首次到达官方目标半径即结束回合，按终止步确定首次到达时间，超时计为失败。共同截断将两档均限制到较短时限。每次重采样以有向格对为单位，三个训练 seed 对同一格对的结果共同抽取。两档任务集合分别进行 10,000 次独立重抽，差值区间条件于这三个固定训练 seed 及预先筛选的分支。',
         '', '地图最短路距离、直线距离、绕路比、确定性最短路上的拐弯和岔口数量用于解释任务组成。各档实际目标和起点加入原模拟器噪声。任务几何按格中心定义。','',
         '[完整尺度表与首次到达、超时统计](analysis/task_scales.csv) · [按训练 seed](analysis/by_seed.csv) · [按任务几何](analysis/strata.csv) · [共同物理时限](analysis/common_time.csv) · [逐组晋级账本](scale_decision.json) · [检查点和逐回合数据](analysis/result_sources.csv)'])
    return finish(root,doc,tables,ledger,dict(episodes=16200,medium=8100,adaptive=8100,weights=81,
                  groups=27,large_groups=promoted,half_medium_groups=27-promoted,training_updates=0))


def stitch_report(root,cfg):
    local=local_root(root)
    grouped=navigate_models(local)
    tables={k:[] for k in ('task_scales','by_seed','strata','paired','paired_strata','training')}
    ledger=[]
    refs={}
    reused_nav=0
    for (body,method),models in grouped.items():
        nav=models[0]
        teacher=read(root/'teachers'/body/method/'result.json')
        if (teacher['env'],teacher['seed'],teacher['method'],teacher['updates'])!=(f'{body}maze-giant-stitch-v0',0,method,1000000):
            raise ValueError(f'Wrong Stitch baseline for {body}/{method}')
        tables['training'].append(dict(body=body,method=method,seed=0,updates=teacher['updates'],
            reused=teacher['reused'],new_updates=0 if teacher['reused'] else teacher['updates'],
            checkpoint=teacher['checkpoint'],checkpoint_sha256=teacher['checkpoint_sha256'],
            flags_sha256=teacher['flags_sha256'],source_signature=teacher['source_signature']))
        for bank in ('official','medium'):
            # Prefer a new control if the comparison run includes its own completed attempt.
            external=not (root/'evaluations'/nav['id']/bank/'result.json').exists()
            if external and bank!='medium':raise ValueError('Missing new official Navigate control')
            left=load_evaluation(root,teacher,bank)
            right=load_evaluation(local if external else root,nav,bank)
            bank_root=root if bank=='official' else local
            check_pairing([left,right],match_reset=True)
            check_pairing([refs.setdefault((body,bank),left),left],match_reset=True)
            for ev in (left,right):verify_context(ev,bank_root)
            if external:reused_nav+=100
            ledger.extend([left,right])
            for label,ev in [('stitch',left),('navigate',right)]:
                aggregate_set(tables,body,method,label,bank,[ev],cfg)
            ok=left.success.astype(np.int8); ref=right.success.astype(np.int8)
            dif=ok-ref
            draws=task_draws(left,cfg)
            low,high=ci(dif[draws].mean(axis=1)*100)
            record=dict(body=body,method=method,bank=bank,episodes=len(ok),stitch_successes=int(ok.sum()),navigate_successes=int(ref.sum()),
                delta_pp=float(dif.mean()*100),rescued=int((dif>0).sum()),harmed=int((dif<0).sum()),ci_lo_pp=low,ci_hi_pp=high,
                reused_navigate=external,reset_cohort_sha256=left.summary['cohort_sha256'])
            tables['paired'].append(record)
            for field,value,mask in by_geometry([left]):
                tables['paired_strata'].append(dict(body=body,method=method,bank=bank,stratum=field,value=value,episodes=int(mask.sum()),
                    stitch_successes=int(ok[mask].sum()),navigate_successes=int(ref[mask].sum()),
                    delta_pp=float(dif[mask].mean()*100),rescued=int((dif[mask]>0).sum()),harmed=int((dif[mask]<0).sum())))
    if len(ledger)!=108 or len(tables['training'])!=27 or sum(r.result['episodes'] for r in ledger)!=10800:
        raise ValueError('Stitch comparison must include 10,800 model-episode rows')
    doc=['# Giant 原生策略在 Stitch 和 Navigate 训练后的对比','',
         '每个单元格按同一方法与训练 seed 0 配对，在 100 个相同的物理任务上比较。命中数按 Stitch / Navigate 顺序列出，各自分母均为 100。配对差的正号表示 Stitch 成功率较高。','',
         '| 身体 | 方法 | 官方命中数 | 官方差（百分点，95% 区间） | 官方救回 / 损害 | Medium 命中数 | Medium 差（百分点，95% 区间） | Medium 救回 / 损害 |',
         '|---|---|---:|---:|---:|---:|---:|---:|']
    pair_index={(r['body'],r['method'],r['bank']):r for r in tables['paired']}
    for body,method in grouped:
        cells=[]
        for bank in ('official','medium'):
            row=pair_index[body,method,bank]
            cells.extend([f"{row['stitch_successes']} / {row['navigate_successes']}",
                          f"{row['delta_pp']:+.1f} {x100_interval([row['ci_lo_pp'],row['ci_hi_pp']])}",
                          f"{row['rescued']} / {row['harmed']}"])
        doc.append('| '+' | '.join([body.capitalize(),method.upper(),*cells])+' |')
    training=tables['training']
    reused_teachers=[f"{t['body'].capitalize()} {t['method'].upper()}" for t in training if t['reused']]
    updates=sum(t['new_updates'] for t in training)
    doc.extend(['',
        f"27 个 Stitch 基线均取 100 万步权重。已登记复用 {len(reused_teachers)} 个（{'、'.join(reused_teachers)}），新训练 {updates:,} 次更新。",
        f"官方与 Medium 各含 5,400 个模型回合，共 10,800 个；其中 {reused_nav:,} 个 Medium Navigate 回合复用已配对的尺度实验对照，新增 {10800-reused_nav:,} 个。",
        '', '官方五任务各含 20 个留出回合，两组用相同的初始物理状态、完整终点、环境与动作随机流。Point / Ant 时限为 1,000 步，Humanoid 为 4,000 步，均对应 100 秒。Medium 使用共享的 100 个有向格对，时限 70 秒。官方成功半径为 Point 1 米、Ant 与 Humanoid 0.5 米。',
        '', '救回指 Navigate 失败而 Stitch 成功，损害指相反情形。官方任务在每个固定任务内重抽配对回合，Medium 重抽配对的有向格对，各 10,000 次。95% 区间条件于当前 seed 0 模型；正负差和零差均保留。',
        '', '[配对成绩与救回/损害](analysis/paired.csv) · [逐任务和几何分层配对](analysis/paired_strata.csv) · [到达时间和超时](analysis/task_scales.csv) · [训练档案](analysis/training.csv) · [逐回合数据和身份](analysis/result_sources.csv)'])
    return finish(root,doc,tables,ledger,dict(episodes=10800,official=5400,medium=5400,reused_navigate_episodes=reused_nav,
        new_episodes=10800-reused_nav,trained_models=27-len(reused_teachers),reused_models=len(reused_teachers),new_updates=updates,seeds=[0]))


def report(root):
    root=Path(root).resolve()
    cfg=read(root/'config.json')
    if cfg['study_kind']=='giant_scale':return scale_report(root,cfg)
    if cfg['study_kind']=='stitch_baselines':return stitch_report(root,cfg)
    raise ValueError(f"Unexpected campaign {cfg['study_kind']}")

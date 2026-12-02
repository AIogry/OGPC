"""Aggregate verified native-policy rollouts for scaled Giant tasks and Stitch comparisons."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from impls.evaluation.statistics import write_csv
from impls.runtime.artifacts import read, sha, stamp, write

BODIES = ('point', 'ant', 'humanoid')
CUSTOM = ('half_medium', 'medium', 'large')
EXTENSION_BANKS = ('medium', 'half_medium', 'quarter_medium')
DOMAINS = ('stitch', 'navigate')
DISTANCES = {'half_medium': {12: 20, 16: 20, 20: 60}, 'medium': {24: 20, 32: 20, 40: 60},
             'large': {48: 20, 56: 20, 60: 40, 76: 20}, 'quarter_medium': {6: 20, 8: 20, 10: 60}}
CAP_SECONDS = {'half_medium': 35., 'medium': 70., 'large': 90., 'official': 100., 'quarter_medium': 17.5}
DIRECTED = ('init_ij', 'goal_ij')
PHYSICS = ('env_seed', 'actor_seed', 'paired_physics_sha256', 'initial_state', 'goal', 'physical_goal')
QUARTER_GEOMETRY = ('initial_fine_ij', 'goal_fine_ij', 'nominal_initial_xy', 'nominal_goal_xy',
                    'initial_endpoint_kind', 'goal_endpoint_kind')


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


def load_evaluation(root, record, bank, *, condition=None):
    """Read the committed attempt only; verify model, controller protocol, counts and pairing keys."""
    if condition not in (None, 'NATIVE', 'EXACT_G4') or condition == 'EXACT_G4' and bank != 'official':
        raise ValueError(f'Unsupported evaluation {bank}/{condition}')
    base = root/'evaluations'/record['id']/('exact_g4' if condition == 'EXACT_G4' else bank)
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
    if condition is not None and (result.get('condition', 'NATIVE'), summary.get('condition', 'NATIVE')) != (condition, condition):
        raise ValueError(f'Wrong policy condition at {base}')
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
    config=read(root/'config.json')
    average=config.get('promotion_average',.90)
    minimum=config.get('promotion_min_seed',.80)
    if not 0 <= average <= 1 or not 0 <= minimum <= 1:
        raise ValueError('Scale promotion thresholds must lie between zero and one')
    rows=[]; assignment={}; references={}
    for (body,method),models in navigate_models(root).items():
        runs=[load_evaluation(root,m,'medium') for m in models]
        for ev in runs:
            verify_context(ev,root)
        check_pairing([references.setdefault(body,runs[0]),*runs],match_reset=True)
        successes=[ev.result['successes'] for ev in runs]
        denominators=[len(ev.rows) for ev in runs]
        percentages=[count*100/denominator for count,denominator in zip(successes,denominators)]
        mean_percent=sum(percentages)/len(percentages)
        promoted=mean_percent>=100*average and min(percentages)>=100*minimum
        target='large' if promoted else 'half_medium'
        rows.append(dict(body=body,method=method,successes_by_seed=successes,episodes_by_seed=denominators,
                         medium_mean_percent=mean_percent,medium_min_percent=min(percentages),
                         decisions_from_records=[r.result['records_sha256'] for r in runs],next_bank=target))
        assignment.update({m['id']:target for m in models})
    path=root/'scale_decision.json'
    decision=dict(method='equal-seed mean and minimum-seed success thresholds',
                  promotion_average=average,promotion_min_seed=minimum,
                  completed_medium_episodes=sum(sum(row['episodes_by_seed']) for row in rows),groups=rows,assignment=assignment)
    if path.is_file():
        saved=read(path)
        historical='all 3 fixed seeds to large if >=270/300 combined and >=80/100 for every seed; otherwise half_medium'
        legacy_matches=(saved.get('method')==historical and (average,minimum)==(.9,.8)
                        and all(saved.get(key)==decision[key] for key in ('completed_medium_episodes','groups','assignment')))
        if saved!=decision and not legacy_matches:
            raise ValueError('Saved scale gate disagrees from registered Medium records')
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
    for task in sorted(set(task_ids)):
        indices=np.flatnonzero(task_ids==task)
        resampled.append(indices[rng.integers(len(indices),size=(n,len(indices)),dtype=np.int32)])
    return np.concatenate(resampled,axis=1)


def ci(values):
    return np.quantile(values,[.025,.975]).tolist()


def boot_means(values,draws):
    # An outcome for each directed pair averages its three fixed model seeds first.
    pair_means=np.mean(np.atleast_2d(values),axis=0)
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
        if ev.bank=='quarter_medium' and any(c[k]!=r[k] for k in QUARTER_GEOMETRY):
            raise ValueError(f'Quarter Medium endpoint metadata differs at {key}')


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


def finish(root,doc,tables,ledger,summary,*,sources=None):
    dest=root/'analysis'
    dest.mkdir(exist_ok=True)
    for name,rows in tables.items():
        if not rows:raise ValueError(f'Missing planned rows for {name}')
        write_csv(dest/f'{name}.csv',rows)
    write_csv(dest/'result_sources.csv',sources if sources is not None else write_episode_index(ledger))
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
         '每行按同一方法与训练 seed 0 配对，在 100 个相同的物理任务上比较。配对差为 Stitch 成功率减去 Navigate 成功率。']
    pair_index={(r['body'],r['method'],r['bank']):r for r in tables['paired']}
    for bank,title in [('official','官方 Giant 长程任务'),('medium','Giant 自建 Medium 任务')]:
        doc.extend(['',f'## {title}','',
                    '| 身体 | 方法 | Stitch 成功数 / 回合 | Navigate 成功数 / 回合 | 配对差（百分点，95% 区间） | 救回 / 损害 |',
                    '|---|---|---:|---:|---:|---:|'])
        for body,method in grouped:
            row=pair_index[body,method,bank]
            n=row['episodes']
            interval=x100_interval([row['ci_lo_pp'],row['ci_hi_pp']])
            doc.append(f"| {body.capitalize()} | {method.upper()} | {row['stitch_successes']}/{n} | "
                       f"{row['navigate_successes']}/{n} | {row['delta_pp']:+.1f} {interval} | "
                       f"{row['rescued']} / {row['harmed']} |")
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


def extension_evaluations(root, cfg):
    records = {r['id']: r for r in inventory(root)}
    expected = {f'{m}__{b}maze-giant-{d}-v0__s0' for b in BODIES for m in cfg['methods'] for d in DOMAINS}
    if set(records) != expected or len(expected) != 54:
        raise ValueError('Extension requires 54 distinct seed-0 input models')
    paths = {d: Path(cfg[f'{prefix}_root']).resolve() for d, prefix in zip(DOMAINS, ('stitch', 'local'))}
    source_by_job = {}
    groups = defaultdict(dict)
    references = {}
    allocation_path = root/'allocation.json'
    allocation = read(allocation_path)
    protocol = read(root/'protocol.json')
    if protocol['allocation_sha256'] != sha(allocation_path):
        raise ValueError('Extension evaluation allocation changed after registration')
    for job in allocation['jobs']:
        identity = job['model_id'], job['bank']
        model, bank = identity
        if identity in source_by_job or model not in records or bank not in EXTENSION_BANKS:
            raise ValueError(f'Invalid or repeated extension allocation {identity}')
        r = records[model]
        body = body_of(r)
        method = r['method']
        domain = r['env'].split('-')[-2]
        if r['seed'] != 0 or f'{method}__{r["env"]}__s0' != model:
            raise ValueError(f'Invalid registered model identity {model}')
        source = Path(job['source_root']).resolve()
        if job['reused']:
            if (source != paths[domain] or bank == 'quarter_medium' or
                    (bank == 'half_medium' and domain != 'navigate')):
                raise ValueError(f'Unexpected historical evaluation source for {identity}')
            if sha(source/'evaluations'/model/bank/'result.json') != job['result_sha256']:
                raise ValueError(f'Frozen historical result changed for {identity}')
        elif source != root or job['result_sha256'] is not None or bank == 'medium':
            raise ValueError(f'Unexpected new evaluation source for {identity}')
        ev = load_evaluation(source, r, bank)
        verify_context(ev, root if bank == 'quarter_medium' else paths['navigate'])
        check_pairing([references.setdefault((body, bank), ev), ev], match_reset=True)
        if ev.result['episodes'] != job['episodes']:
            raise ValueError(f'Actual and allocated denominator differ for {identity}')
        groups[body, method, bank][domain] = ev
        source_by_job[identity] = job
    if set(source_by_job) != {(m, b) for m in records for b in EXTENSION_BANKS}:
        raise ValueError('Incomplete registered extension matrix')
    count = {reused: sum(j['episodes'] for j in source_by_job.values() if j['reused'] == reused)
             for reused in (True, False)}
    if count != {True: allocation['reused_episodes'], False: allocation['new_episodes']} or sum(count.values()) != 16200:
        raise ValueError('Formal rollout totals differ from registered allocation')
    for bank in EXTENSION_BANKS:
        if any(references[body, bank].keys != references[BODIES[0], bank].keys for body in BODIES):
            raise ValueError(f'Endpoint templates differ across bodies at {bank}')
    return groups, source_by_job, count


def replay_trajectory(ev, common_seconds, reused, *, motion_diagnostics=False):
    """Recompute continuous-coordinate first hits from raw trace arrays, preserving trace row order."""
    receipt = ev.result
    ledger = ev.root/receipt['records']
    raw_rows = read(ledger)
    cap = ev.summary['max_episode_steps']
    cutoff = round(common_seconds/ev.dt)
    radius = ev.summary['radius']
    trace = ledger.parent/ev.summary['trajectory']
    with np.load(trace, allow_pickle=False) as arrays:
        xy = arrays['physical_xy']
        actions = arrays['actions']
        xy_offsets = arrays['observation_offsets']
        action_offsets = arrays['action_offsets']
    if (cutoff > cap or action_offsets.size != len(raw_rows)+1 or action_offsets[0] != 0 or
            action_offsets[-1] != len(actions) or xy.shape != (xy_offsets[-1], 2) or
            not np.isfinite(xy).all() or not np.isfinite(actions).all()):
        raise ValueError(f'Invalid raw trace arrays at {trace}')
    checks = {}
    for index, row in enumerate(raw_rows):
        lower, upper = xy_offsets[index:index+2]
        action_start, action_end = action_offsets[index:index+2]
        path = xy[lower:upper]
        steps = len(path)-1
        target = np.asarray(row['physical_goal'], dtype=np.float64)
        offset = path[1:].astype(np.float64)-target
        hits = np.nonzero(offset[:, 0]**2+offset[:, 1]**2 <= radius**2)[0]
        first = int(hits[0])+1 if hits.size else None
        if (not 1 <= steps <= cap or steps != row['steps'] or action_end-action_start != steps or
                not np.array_equal(path[0], row['initial_state'][:2]) or not np.array_equal(path[-1], row['final_xy']) or
                not np.array_equal(actions[action_start], row['first_action']) or
                first != row['first_hit_step'] or (first is not None and first != steps) or
                (first is None and steps != cap) or bool(hits.size) != row['success'] or
                np.hypot(*(path[0]-target)) < 1.5*radius or row['environment_terminated'] != bool(hits.size)):
            raise ValueError(f'Independent raw array replay disagrees with {ledger} at episode {index}')
        delta = np.diff(path, axis=0)
        checked = dict(
            model_id=ev.record['id'], body=body_of(ev.record), method=ev.record['method'],
            domain=ev.record['env'].split('-')[-2], bank=ev.bank, reused=reused,
            pair_id=row['pair_id'], init_ij=row['init_ij'], goal_ij=row['goal_ij'],
            env_seed=row['env_seed'], actor_seed=row['actor_seed'],
            physics_sha256=row['paired_physics_sha256'], grid_distance_m=row['grid_distance_m'],
            trace_episode_index=index, trace_xy_start=int(lower), trace_xy_end=int(upper),
            steps=steps, first_hit_step=first, native_cap_steps=cap, common_cap_steps=cutoff,
            native_success=first is not None, common_success=first is not None and first <= cutoff,
            native_failure='timeout' if first is None else None,
            actual_initial_xy=path[0].tolist(), actual_goal_xy=target.tolist(),
            actual_final_xy=path[-1].tolist(), trajectory_distance_m=float(np.hypot(delta[:, 0], delta[:, 1]).sum()))
        if motion_diagnostics:
            goal_distance = np.linalg.norm(path.astype(np.float64)-target, axis=1)
            final_window = path[-(round(10/ev.dt)+1):].astype(np.float64)
            window_extent = float(np.linalg.norm(final_window-final_window[0], axis=1).max())
            checked.update(task=row['task'], episode=row['episode'], initial_grid_distance=row['initial_grid_distance'],
                           final_grid_distance=row['final_grid_distance'], best_grid_distance=row['best_grid_distance'],
                           start_goal_distance_m=float(goal_distance[0]), final_goal_distance_m=float(goal_distance[-1]),
                           best_goal_distance_m=float(goal_distance.min()), last_10s_max_displacement_m=window_extent,
                           stagnated=first is None and window_extent <= .5)
        checks[key_for(row, ev.bank)] = checked
    return checks


def pair_rates(left, right, *, names=('stitch', 'navigate')):
    a, b = names
    dif = left.astype(np.int8)-right.astype(np.int8)
    return dict(episodes=left.size, **{f'{a}_successes': int(left.sum()), f'{b}_successes': int(right.sum()),
                f'{a}_percent': float(left.mean()*100), f'{b}_percent': float(right.mean()*100)},
                delta_pp=float(dif.mean()*100), rescued=int((dif > 0).sum()), harmed=int((dif < 0).sum()),
                both_success=int((left & right).sum()), both_failure=int((~left & ~right).sum()))


def pair_intervals(left, right, draws, *, names=('stitch', 'navigate')):
    a, b = boot_means(left, draws)*100, boot_means(right, draws)*100
    difference = a-b
    sa, sb, diff = ci(a), ci(b), ci(difference)
    a_name, b_name = names
    return {f'{a_name}_ci_lo': sa[0], f'{a_name}_ci_hi': sa[1],
            f'{b_name}_ci_lo': sb[0], f'{b_name}_ci_hi': sb[1],
            'ci_lo_pp': diff[0], 'ci_hi_pp': diff[1]}, (a, b, difference)


def audit_pair_table(row, left, right, draws, *, names=('stitch', 'navigate')):
    """Reduce raw-hit flags separately and verify the paired means and percentile bounds."""
    checked = {}
    for a, b in zip(left, right):
        label = (int(a), int(b))
        checked[label] = checked.get(label, 0)+1
    counts = (sum(checked.values()), checked.get((1, 1), 0), checked.get((0, 0), 0),
              checked.get((1, 0), 0), checked.get((0, 1), 0))
    total, both_success, both_failure, rescued, harmed = counts
    a, b = names
    if (counts != tuple(row[k] for k in ('episodes', 'both_success', 'both_failure', 'rescued', 'harmed')) or
            (row[f'{a}_successes'], row[f'{b}_successes']) != (both_success+rescued, both_success+harmed) or
            not np.isclose(row['delta_pp'], 100*(rescued-harmed)/total, atol=1e-12)):
        raise ValueError(f'Separate raw-outcome counts differ for {row}')
    draw_left = np.count_nonzero(left[draws], axis=1)
    draw_right = np.count_nonzero(right[draws], axis=1)
    for draws_stat, bounds in ((draw_left, (f'{a}_ci_lo', f'{a}_ci_hi')),
                               (draw_right, (f'{b}_ci_lo', f'{b}_ci_hi')),
                               (draw_left-draw_right, ('ci_lo_pp', 'ci_hi_pp'))):
        samples = np.sort(draws_stat)*100/total
        positions = (samples.size-1)*np.array([.025, .975])
        independently_interpolated = np.interp(positions, np.arange(samples.size), samples)
        if not np.allclose(independently_interpolated, [row[k] for k in bounds], atol=1e-10, rtol=0):
            raise ValueError(f'Separate resampling percentiles differ for {row}')


def report_extension_pair(tables, evs, jobs, draws, common_seconds):
    left, right = evs
    identity = dict(body=body_of(left.record), method=left.record['method'], bank=left.bank)
    check_pairing(evs, match_reset=True)
    replay = [replay_trajectory(ev, common_seconds, job['reused']) for ev, job in zip(evs, jobs)]
    for recovered, ev in zip(replay, evs):
        tables['episode_replay'].extend(recovered[k] for k in ev.keys)
    distances = np.array([r['grid_distance_m'] for r in left.rows])
    results = {}
    for label, cutoff, first_hit_field, name in (
            ('native', None, 'native_success', 'paired'), ('common', common_seconds, 'common_success', 'common_time')):
        a, b = joined_rates(evs, cutoff)
        independent = [np.array([checked[k][first_hit_field] for k in left.keys]) for checked in replay]
        if any(not np.array_equal(main, checked) for main, checked in zip((a, b), independent)):
            raise ValueError(f'Independent raw-hit flags differ for {identity} at {label}')
        intervals, _ = pair_intervals(a[None], b[None], draws)
        seconds = CAP_SECONDS[left.bank] if cutoff is None else cutoff
        location = dict(**identity, budget=label, cap_seconds=seconds, cap_steps=round(seconds/left.dt))
        score = dict(**location, **pair_rates(a, b), **intervals,
                     stitch_reused=jobs[0]['reused'], navigate_reused=jobs[1]['reused'],
                     reset_cohort_sha256=left.summary['cohort_sha256'])
        audit_pair_table(score, *independent, draws)
        tables[name].append(score)
        results[label] = np.stack([a, b])
        for d in DISTANCES[left.bank]:
            in_stratum = distances == d
            tables['paired_strata'].append(dict(**location, grid_distance_m=d,
                                               **pair_rates(a[in_stratum], b[in_stratum])))
        for ev, domain, job in zip(evs, DOMAINS, jobs):
            tables['task_scales'].append(dict(budget=label, reused=job['reused'],
                **outcome_table(identity['body'], identity['method'], domain, ev.bank, [ev], cutoff)))
    return results


def extension_totals(tables, pairs, draws, methods, common_seconds):
    """Jointly resample a shared endpoint template across the listed, fixed models."""
    boot = {}
    for bank in EXTENSION_BANKS:
        for budget in ('native', 'common'):
            for group in (*BODIES, 'all'):
                bodies = BODIES if group == 'all' else (group,)
                pairs_in_group = np.stack([pairs[b, m, bank][budget] for b in bodies for m in methods])
                a, b = pairs_in_group.transpose(1, 0, 2)
                stats, sampled = pair_intervals(a, b, draws[bank])
                boot[group, bank, budget] = sampled
                tables['scale_totals'].append(dict(body=group, bank=bank, budget=budget,
                    cap_seconds=common_seconds if budget == 'common' else CAP_SECONDS[bank],
                    distinct_endpoint_pairs=a.shape[-1], model_pairs=a.shape[0],
                    **pair_rates(a, b), **stats))
    totals = {(r['body'], r['bank'], r['budget']):r for r in tables['scale_totals']}
    for group in (*BODIES, 'all'):
        for longer, shorter in (('medium', 'half_medium'), ('half_medium', 'quarter_medium'), ('medium', 'quarter_medium')):
            for budget in ('native', 'common'):
                a, b = (totals[group, k, budget] for k in (longer, shorter))
                bs_long, bs_short = (boot[group, k, budget] for k in (longer, shorter))
                for name, field, long_sample, short_sample in zip(('stitch', 'navigate', 'stitch_minus_navigate'),
                        ('stitch_percent', 'navigate_percent', 'delta_pp'), bs_long, bs_short):
                    lo, hi = ci(short_sample-long_sample)
                    tables['scale_changes'].append(dict(body=group, budget=budget, longer=longer, shorter=shorter,
                        quantity=name, shorter_minus_longer_pp=b[field]-a[field], ci_lo_pp=lo, ci_hi_pp=hi))


def extension_source_rows(evals, jobs):
    rows = write_episode_index(evals)
    for row, ev in zip(rows, evals):
        path = ev.root/'evaluations'/ev.record['id']/ev.bank/'result.json'
        ledger = Path(row['records'])
        job = jobs[ev.record['id'], ev.bank]
        row.update(reused=job['reused'], source_root=str(ev.root), result=str(path), result_sha256=sha(path),
                   checkpoint_step=ev.result['checkpoint_step'], flags_sha256=ev.record['flags_sha256'],
                   source_signature=ev.record['source_signature'],
                   summary=str(ev.root/ev.result['summary']), trajectory=str(ledger.parent/ev.summary['trajectory']))
    return rows


def extension_failed_attempts(root):
    failures = []
    for attempt in sorted((root/'workers').glob('*/attempt_*')):
        finished = attempt/'exit.json'
        continuing = attempt.parent/'completed.json'
        invocation = attempt/'invocation.json'
        exit_info = read(finished) if finished.is_file() else None
        invocation_info = read(invocation) if invocation.is_file() else None
        if ((exit_info is not None and exit_info['exit_code'] == 0) or
                (exit_info is None and invocation_info is not None and invocation_info['pid'] == os.getpid())):
            continue
        failures.append(dict(job=attempt.parent.name, attempt=attempt.name,
            status='nonzero_exit' if exit_info is not None else 'incomplete',
            exit=exit_info, invocation=invocation_info,
            stdout=str(attempt/'stdout.log'), superseded_by=read(continuing)['attempt'] if continuing.is_file() else None))
    return failures


def extension_findings(tables, methods, count, preflight_episodes, failures, reps):
    bank_names = dict(medium='Medium', half_medium='半 Medium', quarter_medium='四分之一 Medium')
    native = [r for r in tables['scale_totals'] if r['body']=='all' and r['budget']=='native']
    common = [r for r in tables['scale_totals'] if r['body']=='all' and r['budget']=='common']
    limited_changes = next(r for r in tables['scale_changes'] if (r['body'], r['budget'], r['longer'], r['shorter'], r['quantity'])
                           == ('all', 'common', 'medium', 'quarter_medium', 'stitch'))
    limited_nav_change = next(r for r in tables['scale_changes'] if (r['body'], r['budget'], r['longer'], r['shorter'], r['quantity'])
                             == ('all', 'common', 'medium', 'quarter_medium', 'navigate'))
    changes = [limited_changes, limited_nav_change]
    doc = ['# Giant Maze 三档路径尺度评估', '',
           f'三种身体、九种方法均用同一训练 seed 0 的百万步权重，两臂配对。正式回合 {sum(count.values()):,} 个，'
           f'新增 {count[False]:,} 个，复用 {count[True]:,} 个。另做配对预检 {preflight_episodes} 个回合，新增训练更新 0 次。',
           '', '## 三档总体结果', '',
           '| 时限口径 | 尺度 | 秒 | Stitch 成功数 / 回合 | Navigate 成功数 / 回合 | Stitch − Navigate（百分点，95% 区间） |',
           '|---|---|---:|---:|---:|---:|']
    def score(r, domain):
        return f"{r[f'{domain}_successes']:,}/{r['episodes']:,} ({r[f'{domain}_percent']:.1f}%)"

    def effect(r):
        return f"{r['delta_pp']:+.1f} {x100_interval([r['ci_lo_pp'], r['ci_hi_pp']])}"

    for r in (*native, *common):
        budget_name = '原定' if r['budget']=='native' else '统一'
        doc.append(f"| {budget_name} | {bank_names[r['bank']]} | {r['cap_seconds']:g} | {score(r, 'stitch')} | "
                   f"{score(r, 'navigate')} | {effect(r)} |")
    shrink = '、'.join(f"{r['shorter_minus_longer_pp']:+.1f} {x100_interval([r['ci_lo_pp'], r['ci_hi_pp']])}"
                      for r in changes)
    quarter = [r for r in tables['paired'] if r['bank']=='quarter_medium']
    quarter_bodies = [r for r in tables['scale_totals'] if r['body'] in BODIES and
                      r['bank']=='quarter_medium' and r['budget']=='native']
    quarter_signs = Counter(np.sign(r['delta_pp']) for r in quarter)
    quarter_details = '、'.join(f"{r['body'].capitalize()} {effect(r)}" for r in quarter_bodies)
    doc.extend(['', f'统一给 17.5 秒时，四分之一 Medium 相对 Medium 的成功率变化，Stitch 和 Navigate 依次为 '
                f'{shrink} 个百分点（95% 区间）。各档抽取不同端点对，跨档差值描述这些任务集合的变化。',
                f'在四分之一档，Stitch 在 {quarter_signs[1]}/27 组成功率较高、{quarter_signs[0]}/27 组持平、'
                f'{quarter_signs[-1]}/27 组较低。各身体汇总配对差及 95% 区间为 {quarter_details} 个百分点。', ''])
    for table, heading in (('paired', '各档原定时限'), ('common_time', '统一 17.5 秒时限')):
        doc.extend([f'## {heading}', '', '各尺度单元依次列出 Stitch 和 Navigate 的成功数／分母（成功率），'
                    '再列配对差（百分点，95% 区间）。', '',
                    '| 身体 | 方法 | Medium | 半 Medium | 四分之一 Medium |', '|---|---|---:|---:|---:|'])
        rows = {(r['body'], r['method'], r['bank']): r for r in tables[table]}
        for body in BODIES:
            for method in methods:
                data = [rows[body, method, bank] for bank in EXTENSION_BANKS]
                cells = [f"{score(r, 'stitch')} / {score(r, 'navigate')}<br>{effect(r)}" for r in data]
                doc.append('| '+' | '.join([body.capitalize(), method.upper(), *cells])+' |')
        doc.append('')
    doc.extend(['三种身体的控制周期为 Point／Ant 0.1 秒、Humanoid 0.025 秒。成功取逐步物理位置首次进入目标半径，'
                'Point 1 米，Ant／Humanoid 0.5 米。统一时限使用相同轨迹的前 175／700 步。',
                f'按同档有向端点对配对重采样 {reps:,} 次。汇总多方法或三种身体时，同一端点对的结果共同抽取。'
                '跨档各自独立重抽。区间条件于这组冻结模型和题库。',
                '救回指 Stitch 成功且 Navigate 失败，损害指 Stitch 失败且 Navigate 成功。'
                f'工作进程记录了 {len(failures)} 次失败或中断尝试。', '',
                '[总体和分身体结果](analysis/scale_totals.csv) · [原定时限配对](analysis/paired.csv) · '
                '[统一时限配对](analysis/common_time.csv) · [跨档变化](analysis/scale_changes.csv) · '
                '[标称路长分层](analysis/paired_strata.csv) · [模型和逐题轨迹来源](analysis/result_sources.csv) · '
                '[逐题首达复算](analysis/episode_replay.csv) · [独立复核](analysis/independent_replay.json) · '
                '[回合计数](analysis/summary.json) · [分配](allocation.json) · [预检](preflight.json) · '
                '[失败与重试](analysis/failed_attempts.json)'])
    return doc


def extension_report(root, cfg):
    common_seconds = cfg['common_seconds']
    preflight = read(root/'preflight.json')
    preflight_episodes = preflight['probe_episodes']
    if (common_seconds != 17.5 or not preflight['passed'] or preflight_episodes != 24 or
            preflight['allocation_sha256'] != sha(root/'allocation.json') or
            preflight['task_bank_sha256'] != sha(root/'task_bank.json')):
        raise ValueError('Extension timing or preflight receipt differs from the registered design')
    groups, by_job, count = extension_evaluations(root, cfg)
    tables = {name: [] for name in ('paired', 'common_time', 'paired_strata', 'task_scales',
                                       'scale_totals', 'scale_changes', 'episode_replay')}
    models = []
    pairs = {}
    draws = {bank: task_draws(groups[BODIES[0], cfg['methods'][0], bank]['stitch'], cfg, stream=i)
             for i, bank in enumerate(EXTENSION_BANKS)}
    for bank in EXTENSION_BANKS:
        for body in BODIES:
            for method in cfg['methods']:
                group = body, method, bank
                evs = [groups[group][domain] for domain in DOMAINS]
                jobs = [by_job[ev.record['id'], bank] for ev in evs]
                models.extend(evs)
                pairs[group] = report_extension_pair(tables, evs, jobs, draws[bank], common_seconds)
    extension_totals(tables, pairs, draws, cfg['methods'], common_seconds)
    if (len(tables['paired']) != 81 or len(tables['common_time']) != 81 or
            len(tables['episode_replay']) != sum(count.values())):
        raise ValueError('Independent audit found an incomplete result matrix')
    failures = extension_failed_attempts(root)
    reps = cfg.get('bootstrap_replicates', 10000)
    doc = extension_findings(tables, cfg['methods'], count, preflight_episodes, failures, reps)
    sources = extension_source_rows(models, by_job)
    summary = dict(episodes=sum(count.values()), new_episodes=count[False], reused_episodes=count[True],
                   preflight_episodes=preflight_episodes, training_updates=0, models=54, seeds=[0],
                   native_pair_rows=81, common_pair_rows=81, failed_or_interrupted_attempts=len(failures),
                   episodes_by_bank_domain=[dict(bank=bank, domain=domain,
                       new_episodes=sum(r['episodes'] for r in sources if r['bank']==bank and
                                        f'-{domain}-' in r['dataset'] and not r['reused']),
                       reused_episodes=sum(r['episodes'] for r in sources if r['bank']==bank and
                                           f'-{domain}-' in r['dataset'] and r['reused']))
                       for bank in EXTENSION_BANKS for domain in DOMAINS], scale_totals=tables['scale_totals'])
    finish(root, doc, tables, models, summary, sources=sources)
    destination = root/'analysis'
    write(destination/'failed_attempts.json', dict(at=stamp(), attempts=failures))
    checked_tables = ('paired.csv', 'common_time.csv', 'episode_replay.csv', 'result_sources.csv', 'scale_totals.csv')
    write(destination/'independent_replay.json', dict(at=stamp(), status='passed',
          coordinate_recompute='squared physical XY displacement within radius on actions 1 through cap',
          primary_recompute='separate raw-hit flags, contingency counts and sorted bootstrap percentiles',
          bootstrap_seed=cfg['bootstrap_seed'], bootstrap_replicates=reps, native_pair_rows=81, common_pair_rows=81,
          episodes=sum(count.values()), trajectories=len(models), model_checkpoint_hashes_checked=54,
          output_sha256={name:sha(destination/name) for name in checked_tables},
          allocation_sha256=sha(root/'allocation.json'), preflight_sha256=sha(root/'preflight.json'),
          report_source_sha256=sha(Path(__file__))))
    return summary


def report(root):
    root=Path(root).resolve()
    cfg=read(root/'config.json')
    if cfg['study_kind']=='giant_scale':return scale_report(root,cfg)
    if cfg['study_kind']=='stitch_baselines':return stitch_report(root,cfg)
    if cfg['study_kind']=='giant_stitch_scale_extension':return extension_report(root,cfg)
    if cfg['study_kind']=='giant_stitch_exact_g4':
        from impls.evaluation.giant_graph_report import exact_g4_report
        return exact_g4_report(root,cfg)
    raise ValueError(f"Unexpected campaign {cfg['study_kind']}")

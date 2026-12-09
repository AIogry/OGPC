"""Controlled baseline study: prepare, preflight, execute, status, and report.

Use through scripts/legacy/navigation/navigation.py baseline-mechanism. Numerical code stays in
impls/utils, impls/networks and impls/evaluation; generated runs stay in impls/exp.
"""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from impls.runtime.artifacts import worker_source, worker_pythonpath, use_local_diagnostics, freeze_diagnostics
from impls.runtime.artifacts import read,write,sha,stamp,status,dependencies

PROJECT=Path(__file__).resolve().parents[3]
CONFIG=PROJECT/'configs/legacy/baseline_mechanisms/baseline_mechanism_study.json'
FILES=['scripts/legacy/navigation/navigation.py','configs/legacy/baseline_mechanisms/baseline_mechanism_study.json',
       'impls/experiments/__init__.py','impls/legacy/experiments/baseline_study.py','impls/legacy/experiments/baseline_analysis.py',
       'impls/runtime/sources.py', 'impls/runtime/artifacts.py','impls/legacy/utils/baseline_training.py',
       'impls/legacy/evaluation/baseline_interventions.py','impls/legacy/evaluation/baseline_verify.py','impls/legacy/networks/baseline_planner.py',
       'tests/legacy/test_baseline_mechanisms.py','docs/experiments/baseline_mechanism_study_20261116.md']


def spec(kind,job,condition,split='',**kwargs):
    ident='__'.join(str(x) for x in [kind,job,condition,split] if x)
    return {'id':ident,'kind':kind,'job':job,'condition':condition,'split':split,
            'requires':[],**kwargs}


def training_jobs(record,arm,steps,milestones,stage='pilot'):
    job=record['id'];t=spec('train',job,arm,steps=steps)
    result=[t]
    for step in milestones:
        e=spec('eval',job,arm,f'{stage}_{step}',evaluation_split=stage,trained_job=t['id'],checkpoint_step=step,
               requires=[t['id']],evaluation_condition='native')
        result.append(e)
        if not record['env'].startswith('point') and arm in ('continuation','goal_invariance'):
            result.append(spec('eval',job,arm+'_alias',f'{stage}_{step}',evaluation_split=stage,
                    trained_job=t['id'],checkpoint_step=step,requires=[t['id']],evaluation_condition='goal_alias'))
    return result


def prepare(config_path,root=None,preflight=False):
    cfg=read(config_path);root=Path(root or PROJECT / cfg['run_root']).resolve()
    if root.exists():raise FileExistsError(f'Refusing existing campaign {root}')
    root.mkdir(parents=True)
    source=root/'source';source.mkdir()
    for rel in FILES:
        src=PROJECT/rel
        if not src.exists():raise FileNotFoundError(src)
        dst=source/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    freeze_diagnostics(source)
    manifest={p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}
    write(root/'source_manifest.json',manifest)
    use_local_diagnostics()
    from diagnostics.inventory import inventory
    cfg['preflight']=preflight
    cfg['methods_by_env']={e:cfg['methods'] for e in cfg['environments']}
    cfg['episodes_per_task']=cfg['pilot_episodes_per_task']
    cfg['run_root']=str(root)
    if preflight:
        cfg.update(fine_tune_steps=4,training_milestones=[4],scratch_stability_steps=4,
            scratch_stability_milestones=[4],planner_steps=4,planner_training_queries=2048,
            planner_validation_queries=128,pilot_episodes_per_task=1,episodes_per_task=1,
            confirmation_episodes_per_task=1,transfer_episodes_per_task=2,
            cpu_workers=2,gpu_workers=1,log_interval=1)
    records=inventory(cfg,root)
    shutil.copytree(PROJECT / cfg['prior_graph'], root/'data_graph')
    jobs=[]
    for r in records:
        if r['seed']!=cfg['training_pilot_seed']:continue
        point=r['env'].startswith('point')
        if preflight and not point and not (r['method']=='gcivl' and r['env'].startswith('ant')):continue
        arms=cfg['training_arms_point'] if point else cfg['training_arms_body']
        if preflight:arms=cfg['training_arms_point'] if point else ['goal_invariance','bounded_targets']
        elif r['method']=='gcivl':arms=[*arms,cfg['gcivl_extra_arm']]
        if r['method'] in cfg['goal_region_reward_methods']:arms=[*arms,'goal_region_reward']
        for arm in arms:
            if arm=='value_uniform' and r['method']=='gcbc':continue
            jobs.extend(training_jobs(r,arm,cfg['fine_tune_steps'],cfg['training_milestones']))
        conditions=cfg['nontraining_point_conditions'] if point and not preflight else ['native'] if point else ['native','goal_alias']
        for condition in conditions:jobs.append(spec('eval',r['id'],condition,'pilot',evaluation_split='pilot'))
    r=next(r for r in records if r['id']=='gcivl__antmaze-giant-navigate-v0__s0')
    for arm in ('scratch_control','scratch_bounded'):
        jobs.extend(training_jobs(r,arm,cfg['scratch_stability_steps'],cfg['scratch_stability_milestones']))
    if not preflight:
        for r in records:
            if r['env'].startswith('point') and r['seed']!=0:
                jobs.append(spec('eval',r['id'],'native','pilot',evaluation_split='pilot'))
    for seed in ([0] if preflight else cfg['planner_seeds']):
        for variant in cfg['planner_variants']:
            pl=spec('planner',f'seed{seed}',variant,seed=seed,steps=cfg['planner_steps'])
            jobs.append(pl)
            for r in records:
                if not r['env'].startswith('point') or r['seed']!=seed:continue
                if preflight and r['method']!='gcbc':continue
                jobs.append(spec('eval',r['id'],variant,'pilot',evaluation_split='pilot',
                     planner_job=pl['id'],requires=[pl['id']],evaluation_condition='planner'))
    if preflight:
        for condition in cfg['nontraining_point_conditions'][1:]:
            jobs.append(spec('eval','gcbc__pointmaze-giant-navigate-v0__s0',condition,'pilot',evaluation_split='pilot'))
    if len({j['id'] for j in jobs})!=len(jobs):raise ValueError('Duplicate job IDs')
    write(root/'jobs.json',jobs)
    write(root/'campaign.json',{'created_at':stamp(),'authorization':'User authorized broad fourth-round analysis and training on physical GPU1.',
          'config_sha256':sha(root/'config.json'),'source_manifest_sha256':sha(root/'source_manifest.json'),
          'model_count':len(records),'initial_jobs':len(jobs),'training_jobs':sum(j['kind']=='train' for j in jobs),
          'planner_jobs':sum(j['kind']=='planner' for j in jobs),'preflight':preflight})
    write(root/'status.json',{'status':'prepared','updated_at':stamp()})
    print(root,flush=True)
    return root


def output_for(root,j):return Path(root)/'jobs'/j['id']


def worker(root,job_id):
    root=Path(root);dependencies(root)
    j=next(j for j in read(root/'jobs.json') if j['id']==job_id)
    out=output_for(root,j);out.mkdir(parents=True,exist_ok=False)
    status(out,'running',stage='loading',job=job_id)
    try:
        write(out/'job.json',j)
        if j['kind']=='train':
            from impls.legacy.utils.baseline_training import train
            train(root,j['job'],j['condition'],out,j['steps'])
        elif j['kind']=='planner':
            from impls.legacy.networks.baseline_planner import train_planner
            train_planner(root,j['condition'],j['seed'],out,j['steps'])
        elif j['kind']=='eval':
            from impls.legacy.evaluation.baseline_interventions import evaluate
            trained=root/'jobs'/j['trained_job']/f"checkpoint_{j['checkpoint_step']}.pkl" if j.get('trained_job') else None
            planner=root/'jobs'/j['planner_job']/'planner.pkl' if j.get('planner_job') else None
            evaluate(root,j['job'],j.get('evaluation_condition',j['condition']),out,
                     j['evaluation_split'],trained,planner,j.get('count'))
        else:raise ValueError(j['kind'])
    except BaseException as error:
        status(out,'failed',error=repr(error),numerical_failure=isinstance(error,FloatingPointError),traceback=traceback.format_exc())
        raise


def result(root,job_id):
    p=Path(root)/'jobs'/job_id/'summary.json'
    return read(p) if p.exists() else None


def promotions(root):
    """Fixed selection rules; write the exact decision before dispatching new work."""
    cfg=read(root/'config.json');records=read(root/'inventory.json')['selected'];jobs=read(root/'jobs.json')
    new=[];decisions=[];byid={j['id']:j for j in jobs}
    def add(j):
        if j['id'] not in byid:byid[j['id']]=j;new.append(j)
    def rate(job_id):
        r=result(root,job_id);return None if not r else r.get('success_rate')
    def joint_success(nominal,alias):
        a=Path(root)/'jobs'/nominal/'records.json';b=Path(root)/'jobs'/alias/'records.json'
        if not a.exists() or not b.exists():return None
        x={(r['task'],r['episode']):r['success'] for r in read(a)}
        y={(r['task'],r['episode']):r['success'] for r in read(b)}
        if x.keys()!=y.keys():raise ValueError('Goal robustness pairs differ')
        return sum(x[k] and y[k] for k in x)/len(x)
    # Training arms compete against equally trained controls, not only the frozen ancestor.
    for r in records:
        if r['seed']!=0:continue
        stem=r['id'];step=cfg['fine_tune_steps']
        control=rate(spec('eval',stem,'continuation',f'pilot_{step}')['id'])
        if control is None:continue
        candidates=[]
        for arm in ('actor_short','value_uniform','goal_invariance','goal_region_reward','bounded_targets'):
            score=rate(spec('eval',stem,arm,f'pilot_{step}')['id'])
            if score is not None:
                gain=score-control
                if arm=='goal_invariance':
                    ctrl_joint=joint_success(spec('eval',stem,'continuation',f'pilot_{step}')['id'],spec('eval',stem,'continuation_alias',f'pilot_{step}')['id'])
                    arm_joint=joint_success(spec('eval',stem,arm,f'pilot_{step}')['id'],spec('eval',stem,arm+'_alias',f'pilot_{step}')['id'])
                    if ctrl_joint is None or arm_joint is None:continue
                    gain=arm_joint-ctrl_joint if score>=control-.05-1e-12 else -1.
                    decisions.append({'type':'goal_robustness','model':stem,'control_joint':ctrl_joint,'arm_joint':arm_joint,'nominal_gain':score-control})
                candidates.append((gain,arm,score))
        chosen=[x for x in sorted(candidates,reverse=True) if x[0]>=cfg['training_promotion_gain_pp']/100-1e-12][:cfg['training_promotion_max_per_method_environment']]
        decisions.append({'type':'training','model':stem,'control':control,'candidates':candidates,'selected':[x[1] for x in chosen]})
        for _,arm,_ in chosen:
            for seed in cfg['training_seeds']:
                rr=next(x for x in records if x['method']==r['method'] and x['env']==r['env'] and x['seed']==seed)
                for cond in ('continuation',arm):
                    t=spec('train',rr['id'],cond,steps=step);add(t)
                    add(spec('eval',rr['id'],cond,f'confirmation_{step}',evaluation_split='confirmation',
                        trained_job=t['id'],checkpoint_step=step,requires=[t['id']],evaluation_condition='native'))
                    if arm=='goal_invariance':
                        add(spec('eval',rr['id'],cond+'_alias',f'confirmation_{step}',evaluation_split='confirmation',
                            trained_job=t['id'],checkpoint_step=step,requires=[t['id']],evaluation_condition='goal_alias'))
    # Inference screen and confirmation. Each chosen condition is fixed before confirmation.
    for method in cfg['methods']:
        stem=f'{method}__pointmaze-giant-navigate-v0__s0';base=rate(spec('eval',stem,'native','pilot')['id'])
        if base is None:continue
        candidates=[]
        for cond in cfg['nontraining_point_conditions'][1:]:
            if cond.startswith('checkpoint_fixed'):continue
            score=rate(spec('eval',stem,cond,'pilot')['id'])
            reference=base
            if cond.startswith('checkpoint_'):
                fixed=[rate(spec('eval',stem,c,'pilot')['id']) for c in ('checkpoint_fixed800','checkpoint_fixed900')]
                if any(x is None for x in fixed):continue
                reference=max([base,*fixed])
            if score is not None:candidates.append((score-reference,cond,score))
        chosen=[x for x in sorted(candidates,reverse=True) if x[0]>=cfg['nontraining_promotion_gain_pp']/100-1e-12][:cfg['nontraining_promotion_max_per_method']]
        decisions.append({'type':'inference','method':method,'native':base,'candidates':candidates,'selected':[x[1] for x in chosen]})
        for _,cond,_ in chosen:
            for seed in cfg['training_seeds']:
                job=f'{method}__pointmaze-giant-navigate-v0__s{seed}'
                for split in ('confirmation','transfer'):
                    for c in ('native',cond):add(spec('eval',job,c,split,evaluation_split=split))
                    if cond.startswith('checkpoint_'):
                        for c in ('checkpoint_fixed800','checkpoint_fixed900'):add(spec('eval',job,c,split,evaluation_split=split))
        # Planner factorial is screened across all three planner/executor seeds.
        planner_candidates=[]
        for variant in cfg['planner_variants']:
            pairs=[(rate(spec('eval',f'{method}__pointmaze-giant-navigate-v0__s{s}',variant,'pilot')['id']),
                    rate(spec('eval',f'{method}__pointmaze-giant-navigate-v0__s{s}','native','pilot')['id'])) for s in cfg['planner_seeds']]
            if any(a is None or b is None for a,b in pairs):continue
            delta=sum(a-b for a,b in pairs)/len(pairs)
            if delta>=.10-1e-12 and sum(a>b for a,b in pairs)>=2:planner_candidates.append((delta,variant))
        chosen_planners=sorted(planner_candidates,reverse=True)[:2]
        decisions.append({'type':'planner','method':method,'selected':chosen_planners})
        for _,variant in chosen_planners:
            for seed in cfg['planner_seeds']:
                job=f'{method}__pointmaze-giant-navigate-v0__s{seed}';pl=spec('planner',f'seed{seed}',variant)['id']
                for split in ('confirmation','transfer'):
                    add(spec('eval',job,variant,split,evaluation_split=split,planner_job=pl,requires=[pl],evaluation_condition='planner'))
                    add(spec('eval',job,'native',split,evaluation_split=split))
    # A transfer baseline panel is always run, regardless of whether an intervention wins the screen.
    for r in records:
        if r['env'].startswith('point'):
            for cond in ('native','graph_4m'):add(spec('eval',r['id'],cond,'transfer',evaluation_split='transfer'))
    write(root/'promotion_decisions.json',{'decided_at':stamp(),'rule':cfg['confirmation_rule'],'decisions':decisions,'new_jobs':len(new)})
    write(root/'jobs.json',jobs+new)
    return new


def report(root):
    root=Path(root);cfg=read(root/'config.json');jobs=read(root/'jobs.json')
    rows=[];counts={}
    for j in jobs:
        p=output_for(root,j);s=read(p/'status.json') if (p/'status.json').exists() else {'status':'queued'}
        counts[s['status']]=counts.get(s['status'],0)+1
        r=result(root,j['id'])
        rows.append({'id':j['id'],'kind':j['kind'],'model':j['job'],'condition':j['condition'],
                     'split':j.get('evaluation_split'),'additional_updates':j.get('checkpoint_step'), 'status':s['status'],'summary':r})
    physical=sum(r['summary'].get('episodes',0) for r in rows if r['kind']=='eval' and r['summary'])
    write(root/'analysis/aggregate.json',{'updated_at':stamp(),'status_counts':counts,'physical_episodes':physical,'rows':rows})
    lines=['# 第四轮：baseline 缺陷与针对性修复','',f'更新：{stamp()}。状态：{counts}。已保存评估回合：{physical}。',
           '', '结果持续写入本文件。未完成的条件不计零分；初筛与确认分开。所有训练仅使用 GPU1，闭环评测在 CPU。',
           '', '普通续训与干预从相同检查点开始，保留优化器与目标网络；状态抽样流配平。路线蒸馏是新增规划器，不是原算法成绩。',
           '', '| 模型 | 条件 | 阶段 | 回合 | 成功率 |','|---|---|---|---:|---:|']
    for r in rows:
        if r['kind']=='eval' and r['summary']:
            s=r['summary'];stage=r['split']+(f" / +{r['additional_updates']}" if r['additional_updates'] is not None else '')
            lines.append(f"| {r['model']} | {r['condition']} | {stage} | {s['episodes']} | {100*s['success_rate']:.2f}% |")
    lines+=['','## 训练与数据可靠性','', '每个任务保留 protocol、输入哈希、训练历史或完整动作／观测轨迹。原始模型只读。',
            '冻结源码、预先配置和晋级规则均在本 campaign 内。零成功、数值失败和未晋级条件都保留。',
            '', '新起终点组合仅用于 transfer，不用于训练或晋级。它们来自同地图验证状态，不能称作新地图泛化。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return counts


def process_identity(pid):
    st=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
    return {'pid':pid,'start_ticks':int(st[19])}


def execute(root):
    root=Path(root);cfg=read(root/'config.json');dependencies(root)
    lock=(root/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Verify physical GPU identity; all training children receive only this UUID.
    hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name','--format=csv,noheader'],text=True)
    if not any(line.strip().startswith(str(cfg['physical_gpu'])+',') and cfg['gpu_uuid'] in line for line in hardware.splitlines()):
        raise ValueError('Authorized physical GPU identity changed')
    if not (root/'planner_data/metadata.json').exists() or not (root/'transfer_bank.json').exists():
        env=child_environment(root,cpu=True)
        cmd=[sys.executable,str(worker_source()/'scripts/legacy/navigation/navigation.py'),'baseline-mechanism','prepare-data','--root',str(root)]
        with (root/'prepare_data.log').open('ab') as stream:
            subprocess.run(cmd,env=env,cwd=worker_source(),stdout=stream,stderr=subprocess.STDOUT,check=True)
    live=[];finished=set();failed=set();promoted=(root/'promotion_decisions.json').exists();started=time.monotonic()
    (root/'logs').mkdir(exist_ok=True)
    try:
        while True:
            jobs=read(root/'jobs.json')
            for j in jobs:
                p=output_for(root,j)/'status.json'
                if p.exists():
                    state=read(p)['status']
                    if state=='completed':finished.add(j['id'])
                    elif state in ('failed','blocked_dependency'):failed.add(j['id'])
            keep=[]
            for proc,item in live:
                code=proc.poll()
                if code is None:keep.append((proc,item));continue
                p=output_for(root,item)
                if code!=0 or not (p/'status.json').exists() or read(p/'status.json')['status']!='completed':
                    failed.add(item['id'])
                    if not (p/'status.json').exists():status(p,'failed',error=f'Worker exit {code} before status')
                else:finished.add(item['id'])
            live=keep;active={j['id'] for _,j in live}
            queued=[j for j in jobs if j['id'] not in finished|failed|active]
            for j in queued[:]:
                if any(dep in failed for dep in j.get('requires',[])):
                    status(output_for(root,j),'blocked_dependency',requires=j['requires']);failed.add(j['id']);queued.remove(j)
            for cpu,capacity in [(False,cfg['gpu_workers']),(True,cfg['cpu_workers'])]:
                used=sum((j['kind']=='eval')==cpu for _,j in live)
                ready=[j for j in queued if (j['kind']=='eval')==cpu and all(d in finished for d in j.get('requires',[]))]
                # Short finetuning and planner jobs precede long scratch stability jobs.
                ready.sort(key=lambda j:(j.get('steps',0)>100000,j['kind']!='planner',jobs.index(j)))
                for j in ready[:max(0,capacity-used)]:
                    if not cpu:
                        memory=subprocess.check_output(['nvidia-smi','--id='+cfg['gpu_uuid'],'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
                        if int(memory.strip())<5000:break
                    out=output_for(root,j)
                    if out.exists():raise RuntimeError(f'Stale incomplete output requires explicit review: {out}')
                    env=child_environment(root,cpu)
                    slots=list(range(capacity));taken={x['slot'] for _,x in live if (x['kind']=='eval')==cpu}
                    slot=next(s for s in slots if s not in taken)
                    available=sorted(os.sched_getaffinity(0))
                    total_slots=cfg['cpu_workers']+cfg['gpu_workers'];idx=slot+(cfg['gpu_workers'] if cpu else 0)
                    affinity=available[idx::total_slots]
                    cmd=['taskset','-c',','.join(map(str,affinity)),sys.executable,'-u',str(worker_source()/'scripts/legacy/navigation/navigation.py'),
                         'baseline-mechanism','worker','--root',str(root),'--job',j['id']]
                    with (root/'logs'/f"{j['id']}.log").open('xb') as stream:
                        proc=subprocess.Popen(cmd,env=env,cwd=worker_source(),stdin=subprocess.DEVNULL,stdout=stream,
                                              stderr=subprocess.STDOUT,start_new_session=True)
                    item={**j,'slot':slot,**process_identity(proc.pid),'command':cmd,'started_at':stamp()}
                    live.append((proc,item));queued.remove(j)
                    print('STARTED',j['id'],proc.pid,flush=True)
            counts=report(root)
            write(root/'launcher.json',{'status':'running','updated_at':stamp(),'launcher':process_identity(os.getpid()),
                'live':[j for _,j in live],'finished':len(finished),'failed':len(failed),'queued':len(queued),
                'elapsed_seconds':time.monotonic()-started,'gpu_uuid':cfg['gpu_uuid'],'status_counts':counts})
            if not live and not queued:
                if not promoted and not cfg['preflight']:
                    from impls.legacy.experiments.baseline_analysis import analyze
                    analyze(root)
                    promotions(root);promoted=True;continue
                final='completed' if not failed else 'completed_with_failures'
                from impls.legacy.experiments.baseline_analysis import analyze
                analyze(root)
                from impls.legacy.evaluation.baseline_verify import verify
                verify(root)
                status(root,final,jobs=len(jobs),failed=sorted(failed),elapsed_seconds=time.monotonic()-started)
                write(root/'launcher.json',{'status':final,'updated_at':stamp(),'live':[],'finished':len(finished),'failed':len(failed)})
                break
            if not live and queued and not any(all(d in finished for d in j.get('requires',[])) for j in queued):
                raise RuntimeError('Unresolvable dependency graph')
            time.sleep(10)
    except BaseException:
        for proc,j in live:
            if proc.poll() is None:proc.terminate()
        for proc,j in live:
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        status(root,'interrupted',error=traceback.format_exc());raise
    finally:lock.close()


def child_environment(root,cpu):
    cfg=read(Path(root)/'config.json');env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='' if cpu else cfg['gpu_uuid'],JAX_PLATFORMS='cpu' if cpu else 'cuda',
        XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='.40',
        XLA_FLAGS='--xla_gpu_deterministic_ops',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(cfg['physical_gpu']),
        PYTHONHASHSEED='0',PYTHONPATH=worker_pythonpath())
    return env


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','preflight','prepare-data','execute','worker','status','report','verify'])
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--job')
    parser.add_argument('--phase')
    args=parser.parse_args()
    root=Path(args.root or PROJECT/read(args.config)['run_root']).resolve()
    campaign_config = root/'config.json' if (root/'config.json').is_file() else args.config
    if read(campaign_config).get('study_kind') in ('giant_scale','stitch_baselines','giant_stitch_scale_extension',
                                                  'giant_stitch_exact_g4'):
        from impls.legacy.experiments.stitch_campaign import main as campaign_main
        return campaign_main(args.action,root,args.config,args.job,args.phase)
    if args.action in ('prepare','preflight'):prepare(args.config,args.root,args.action=='preflight');return
    root=args.root or PROJECT / read(args.config)['run_root']
    if args.action=='worker':worker(root,args.job)
    elif args.action=='execute':execute(root)
    elif args.action=='prepare-data':
        dependencies(root)
        if not (root/'planner_data/metadata.json').exists():
            from impls.legacy.networks.baseline_planner import prepare_queries
            prepare_queries(root)
        if not (root/'transfer_bank.json').exists():
            from impls.legacy.evaluation.baseline_interventions import create_transfer_bank
            create_transfer_bank(root)
    elif args.action=='report':
        from impls.legacy.experiments.baseline_analysis import analyze
        print(report(root));print(analyze(root))
    elif args.action=='verify':
        from impls.legacy.evaluation.baseline_verify import verify
        print(verify(root))
    else:
        print(__import__('json').dumps(read(root/('launcher.json' if (root/'launcher.json').exists() else 'status.json')),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

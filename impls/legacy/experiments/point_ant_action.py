"""Register and run paired graph-teacher and direct-student navigation comparisons."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from impls.runtime.artifacts import baseline_artifact, read, sha, stamp, write
from impls.runtime.sources import local_teacher_source

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / 'configs/legacy/action_distillation/point_ant_action.json'


def register(root, cfg):
    plan = REPO / cfg['plan']
    source = baseline_artifact(cfg['inventory'])
    original = read(source)
    records = []
    data = {}
    for body in cfg['bodies']:
        dataset = f'{body}maze-giant-navigate-v0'
        path = Path(cfg['raw_directory']) / (dataset + '.npz')
        digest = sha(path)
        if digest != cfg['raw_sha256'][body]:
            raise ValueError(f'{dataset} bytes differ from plan')
        data[body] = dict(path=str(path), sha256=digest)
        for method in cfg['methods']:
            for seed in cfg['seeds']:
                item, = [r for r in original['selected'] if (r['env'],r['method'],r['seed']) == (dataset,method,seed)]
                art = Path(item['artifacts'])
                flags = read(art / 'flags.json')
                if ((flags['env_name'], flags['seed'], flags['agent']['agent_name']) != (dataset,seed,method)
                    or sha(art/'flags.json') != item['flags_sha256']
                    or sha(item['checkpoint']) != item['checkpoint_sha256']
                    or read(art/'checkpoint_1000000.json')['sha256'] != item['checkpoint_sha256']):
                    raise ValueError(f"Incorrect identity for {item['id']}")
                records.append(item)
    for signature in {r['source_signature'] for r in records}:
        local_teacher_source(next(r for r in records if r['source_signature']==signature))
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(plan,root/'plan.md')
    write(root/'config.json',cfg)
    write(root/'inventory.json',dict(selected=records, source=str(source), sha256=sha(source)))
    write(root/'protocol.json',dict(registered_at=stamp(),plan_sha256=sha(plan),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        data=data, config_sha256=sha(root/'config.json'), inventory_sha256=sha(root/'inventory.json'),
        rounds=[[0],[1,2]], point_reuse='Verify historical NATIVE and ACTION_G4 on episodes 310-349',
        ant_diagnostic='EXACT_G2 for all nine seed-0 teachers', official_evaluations=25200,
        planned_new_students=48,updates_per_student=30000,
        checkpoint_updates=1000000, interval='paired episode bootstrap within each fixed seed and task',
        source_freeze='Freeze the numerical implementation before dispatching formal workers.'))
    write(root/'status.json',dict(status='registered',at=stamp(),teachers=len(records)))
    print(f'Registered {len(records)} verified teachers in {root}',flush=True)


def benchmark(root):
    """Measure one Ant teacher on an unscored physical prefix to size worker pools."""
    import numpy as np
    from impls.runtime.artifacts import use_local_diagnostics
    os.environ.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                      MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
    use_local_diagnostics()
    from diagnostics.adapter import Policy
    record=next(r for r in read(root/'inventory.json')['selected']
                if r['id']=='gcivl__antmaze-giant-navigate-v0__s0')
    policy=Policy(record,platform='cpu')
    try:
        obs,info=policy.env.reset(seed=2026111900,options={'task_id':1})
        goal=info['goal']
        key=policy.jax.random.PRNGKey(2026111900)
        first=policy.actions(obs[None],goal[None],key[None])[0]
        if (obs.shape,goal.shape,first.shape)!=((29,),(29,),(8,)):
            raise ValueError('Ant controller dimensions disagree with protocol')
        start=time.monotonic()
        for i in range(64):
            act=policy.actions(obs[None],goal[None],policy.jax.random.fold_in(key,i)[None])[0]
            obs,_,done,truncated,_=policy.env.step(act)
            if done or truncated:
                break
        elapsed=time.monotonic()-start
        write(root/'preflight/throughput.json',dict(at=stamp(),model=record['id'],checkpoint=record['checkpoint_sha256'],
              source_sha256=sha(__file__),scope='Single unscored native Ant CPU controller with MuJoCo, after compilation',
              steps=i+1,wall_seconds=elapsed,steps_per_second=(i+1)/elapsed,
              affinity=sorted(os.sched_getaffinity(0)),goal=goal,first_action=first))
        print(f'Ant 29-D goal -> 8-D action, {(i+1)/elapsed:.1f} single-environment steps/s')
    finally:
        policy.env.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['register','register-continuation','register-mechanisms','benchmark','dispatch','status','worker'])
    parser.add_argument('--root',type=Path)
    parser.add_argument('job',nargs='*')
    args=parser.parse_intermixed_args(argv)
    registration_configs = {'register-continuation': 'ant_action_continuation.json',
                            'register-mechanisms': 'ant_distillation_mechanisms.json'}
    config = CONFIG.with_name(registration_configs[args.stage]) if args.stage in registration_configs else CONFIG
    cfg=read(config)
    root=(args.root or (REPO/cfg['run_root'])).resolve()
    if args.stage=='register':
        register(root,cfg)
    elif args.stage=='register-continuation':
        from impls.legacy.experiments.action_continuation import register as register_continuation
        register_continuation(root,REPO,cfg)
    elif args.stage=='register-mechanisms':
        from impls.legacy.experiments.distillation_mechanisms import register as register_mechanisms
        register_mechanisms(root,REPO,cfg)
    elif args.stage=='benchmark':
        benchmark(root)
    elif args.stage=='status':
        print(json.dumps(read(root/'status.json'),ensure_ascii=False,indent=2))
    else:
        from impls.legacy.experiments import point_ant_dispatch as point_ant_dispatch
        if args.stage=='dispatch':
            point_ant_dispatch.dispatch(root, phase=args.job[0] if args.job else None)
        else:
            point_ant_dispatch.worker(root,*args.job)
    return 0

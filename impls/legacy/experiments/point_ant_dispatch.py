from impls.runtime.queue import Job, _fixed_gpu_slots, _gpu_devices, _gpu_sample, _measure_worker, _nvidia_rows, invoke, run_process, run_wave, snapshot
"""Bounded, restartable worker queue for OGPC experiments."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from impls.runtime.locks import dispatcher_lock
from impls.runtime.artifacts import read, sha, stamp, write
from impls.runtime.execution import gpu_lock

REPO = Path(__file__).resolve().parents[3]




def worker(root,stage,*args):
    kind = read(root/'config.json').get('study_kind')
    if kind=='distillation_mechanisms':
        from impls.legacy.experiments.distillation_mechanisms import worker as mechanisms_worker
        return mechanisms_worker(root,stage,*args)
    if kind=='action_student_continuation':
        from impls.legacy.experiments.action_continuation import worker as continuation_worker
        return continuation_worker(root,stage,*args)
    if stage=='prepare':
        from impls.legacy.utils.point_ant_routes import prepare
        prepare(root,*args)
    elif stage=='allocate':
        from impls.legacy.evaluation.point_ant_episodes import allocate
        allocate(root)
    elif stage=='report':
        from impls.legacy.evaluation.point_ant import report
        report(root)
    elif stage=='evaluate':
        from impls.legacy.evaluation.point_ant import evaluate
        body,method,seed,condition=args
        evaluate(root,body,method,int(seed),condition)
    else:
        from impls.legacy.utils import point_ant_students as students
        body,method,seed=args
        operation={'preflight':students.preflight,'label':students.label,'train':students.train}[stage]
        operation(root,body,method,int(seed))




def jobs(cfg,seeds):
    plan=[]
    preflights=[]
    evaluations=[]
    for seed in seeds:
        for method in cfg['methods']:
            for body in cfg['bodies']:
                key=(body,method,str(seed))
                probe=Job(('preflight',*key))
                preflights.append(probe)
                reuse=body=='point' and method in ('gcivl','coghp')
                train=None
                if not reuse:
                    label=Job(('label',*key),(probe.name,))
                    train=Job(('train',*key),(label.name,))
                    plan.extend((label,train))
                conditions=cfg['conditions']+(['EXACT_G2'] if body=='ant' and seed==0 else [])
                for arm in conditions:
                    deps=(train.name,) if train and arm=='ACTION_G4' else ()
                    evaluations.append((('evaluate',*key,arm),deps))
    gates=tuple(j.name for j in preflights)
    return [*preflights,*plan,*(Job(a,dep+gates) for a,dep in evaluations)]


















def dispatch(root, *, phase=None):
    from impls.legacy.experiments.point_ant_action import benchmark
    cfg=read(root/'config.json')
    protocol=read(root/'protocol.json')
    for filename,field in [('config.json','config_sha256'),('inventory.json','inventory_sha256'),('plan.md','plan_sha256')]:
        if sha(root/filename)!=protocol[field]:
            raise ValueError(f'Registered {filename} changed')
    with dispatcher_lock(root):
        try:
            if cfg.get('study_kind')=='distillation_mechanisms':
                from impls.legacy.experiments.distillation_mechanisms import dispatch as mechanisms_dispatch
                return mechanisms_dispatch(root,cfg,phase)
            if phase:
                raise ValueError('Phase selection requires a distillation-mechanisms run')
            if cfg.get('study_kind')=='action_student_continuation':
                from impls.legacy.experiments.action_continuation import dispatch as continuation_dispatch
                source = snapshot(root)
                revision = root/'active_source.json'
                if revision.exists():
                    change = read(revision)
                    revised_root = (root/change['directory']).resolve()
                    if not revised_root.is_relative_to(root/'revisions') or not (revised_root/'source').is_dir():
                        raise ValueError('Expected an existing registered revision')
                    revised = snapshot(revised_root)
                    if (sha(revised/'manifest.json') != change['manifest_sha256'] or
                        sha(source/'manifest.json') != change['original_manifest_sha256']):
                        raise ValueError('Source revision identity differs from registration')
                    source = revised
                return continuation_dispatch(root,source,cfg)
            if not (root/'preflight/throughput.json').exists():
                benchmark(root)
            source=snapshot(root)
            route_manifest = root/'inputs/route_source.json'
            if route_manifest.exists():
                for rel,digest in read(route_manifest)['sources'].items():
                    if sha(source/rel)!=digest:
                        raise ValueError(f'Prepared route source differs: {rel}')
            early_manifest = root/'preflight/source_manifest.json'
            if early_manifest.exists():
                for rel,digest in read(early_manifest).items():
                    if rel.startswith(('vendor/', 'impls/utils/', 'impls/networks/', 'configs/')) or rel=='impls/legacy/evaluation/stitch_action.py':
                        if sha(source/rel)!=digest:
                            raise ValueError(f'Early teacher/label worker source differs: {rel}')
            run_wave(root,source,[Job(('prepare',body)) for body in cfg['bodies']]+[Job(('allocate',))],cfg,'inputs')
            write(root/'dispatch.json',dict(started=stamp(),pid=os.getpid(),python=sys.executable,
                cpu_workers=cfg['cpu_workers'],gpu=cfg['gpu_uuid'],gpu_workers=1,
                allocation_sha256=sha(root/'episode_allocation.json'),source_manifest_sha256=sha(source/'manifest.json'),
                throughput=read(root/'preflight/throughput.json')))
            for group in protocol['rounds']:
                run_wave(root,source,jobs(cfg,group),cfg,'seeds '+','.join(map(str,group)))
            run_wave(root,source,[Job(('report',))],cfg,'report')
            write(root/'status.json',dict(status='completed',at=stamp(),report='FINDINGS.md'))
        except BaseException as exc:
            write(root/'status.json',dict(status='interrupted',at=stamp(),pid=os.getpid(),error=str(exc)))
            raise

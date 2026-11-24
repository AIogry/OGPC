"""Prepare source-isolated Giant-Stitch baselines and train using their original recipes."""
import csv
import fcntl
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np

from impls.experiments.stitch_action import teacher_invocation
from impls.utils.baseline_support import baseline_artifact, read, sha, stamp, write
from impls.utils.ogpc_sources import local_teacher_source

REFERENCE = 'impls/exp/baseline/diagnostics_20261116_mechanism_repair/inventory.json'
POINT_ARCHIVE = 'impls/exp/baseline/action_g4_pointmaze_giant_stitch_20261118/teacher'
RAW = '/data/qijunrong/06-RL/offline-rl/data/raw_ogbench'
FINAL = 1_000_000
TRAIN_HASH = {
    'point': '73cb5b24aad0328d1895f6ff1cc87d44cf4691917cacfec4c574a605538a79da',
    'ant': 'c697fa4ebd0442d66839e1e4a57092657195e52e8905155903d4d21363eb886e',
    'humanoid': 'f9052874fced91edee5615ae9c6814c15e79f050efeecb2d84a5bb69a9f0bf3e',
}
# The signed baseline flag dictionary also includes host-dependent absl logging/test flags.
SCIENTIFIC_FLAGS = ('agent','seed','run_group','fixed_validation_batch','train_dataset_seed',
                    'validation_dataset_seed','environment_seed','eval_seed','eval_on_cpu',
                    'eval_only','eval_tasks','eval_episodes','eval_interval','eval_gaussian',
                    'eval_temperature','video_episodes','video_frame_skip','log_interval',
                    'require_gpu','require_deterministic_gpu','checkpoint_signature_required',
                    'experiment_code_signature','experiment_git_commit','save_interval','save_steps','train_steps')


def dataset_identity(raw, body):
    dataset = f'{body}maze-giant-stitch-v0'
    parts = {}
    for subset,suffix in [('train',''),('validation','-val')]:
        path = raw/(dataset+suffix+'.npz')
        digest = sha(path)
        if subset == 'train' and digest != TRAIN_HASH[body]:
            raise ValueError(f'Training data differ from registered source: {path}')
        with ZipFile(path) as z:
            shapes = {}
            for field in ('observations','actions'):
                with z.open(field+'.npy') as f:
                    version = np.lib.format.read_magic(f)
                    reader = np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
                    shapes[field] = reader(f)[0]
        with np.load(path,allow_pickle=False) as z:
            ends = z['terminals'].astype(bool).reshape(-1)
        if not ends[-1] or any(v[0]!=len(ends) for v in shapes.values()) or not ends.any():
            raise ValueError(f'Incomplete trajectory arrays: {path}')
        parts[subset] = dict(path=str(path),sha256=digest,bytes=path.stat().st_size,rows=len(ends),
                             episodes=int(ends.sum()),transitions=int((~ends).sum()),**shapes)
    return parts


def record_for(body, method, template, data, artifacts, *, steps=FINAL, preflight=False, gpu=None):
    flags = read(artifacts/'flags.json')
    original = read(Path(template['artifacts'])/'flags.json')
    dataset = f'{body}maze-giant-stitch-v0'
    expected = {k:original[k] for k in SCIENTIFIC_FLAGS}
    if preflight:
        expected.update(train_steps=steps, eval_interval=steps+1, eval_tasks=1, eval_episodes=1, eval_seed=2026112301,
                        save_steps=[str(steps)], save_interval=steps, log_interval=min(250,steps))
    if any(flags[k]!=v for k,v in expected.items()) or flags['env_name']!=dataset or flags['seed']!=0:
        differences = {k:(flags[k],v) for k,v in expected.items() if flags[k]!=v}
        raise ValueError(f'Training flags mismatch for {method}/{body}: {differences}')
    done = read(artifacts/'completion.json')
    rt = read(artifacts/'reproducibility.json')
    metadata = read(artifacts/'checkpoint_metadata.json')
    side = read(artifacts/f'checkpoint_{steps}.json')
    cp = artifacts/f'params_{steps}.pkl'
    if (done['status'],done['final_step'],side['step'],side['metadata'],done['metadata'])!=(
            'completed',steps,steps,metadata,metadata):
        raise ValueError('Incomplete training or checkpoint metadata mismatch')
    if (metadata['code_signature'],metadata['config'],metadata['environment'],metadata['seed'])!=(
            template['source_signature'],flags['agent'],dataset,0):
        raise ValueError('Mismatched source, agent, environment or seed')
    sizes=rt['data_sizes']
    if (sizes['train_rows'],sizes['train_valid_transitions'],sizes['validation_rows'],rt['jax_backend'])!=(
            data['train']['rows'],data['train']['transitions'],data['validation']['rows'],'gpu'):
        raise ValueError('Actual framework dataset or JAX backend differs')
    if rt['package_versions'] != read(Path(template['artifacts'])/'reproducibility.json')['package_versions']:
        raise ValueError('Training package versions differ')
    if gpu is not None and rt['cuda_visible_devices'] != str(gpu):
        raise ValueError('Actual training device differs from requested GPU')
    if sha(cp)!=side['sha256'] or Path(flags['dataset_dir'])!=Path(data['train']['path']).parent:
        raise ValueError('Checkpoint or data location differs')
    with (artifacts/'eval.csv').open() as f:
        evalrows = list(csv.DictReader(f))
    if not evalrows or (not preflight and int(evalrows[-1]['step'])!=FINAL):
        raise ValueError('Missing registered terminal training evaluation')
    final = evalrows[-1]
    return dict(id=f'{method}__{dataset}__s0',method=method,seed=0,env=dataset,source=template['source'],
                source_signature=metadata['code_signature'],artifacts=str(artifacts),checkpoint=str(cp),
                checkpoint_sha256=side['sha256'],flags_sha256=sha(artifacts/'flags.json'),updates=steps,
                status='completed',dataset_identity=data,training_elapsed_seconds=done['elapsed_seconds'],
                cuda_visible_devices=rt['cuda_visible_devices'],
                task_final={k:float(v) for k,v in final.items() if k.startswith('evaluation/task')},
                final_success=float(final['evaluation/overall_success']))


def prepare(root,bodies,methods,raw_directory=RAW):
    root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    path=root/'training_plan.json'
    if path.exists():
        return read(path)
    src=baseline_artifact(REFERENCE)
    records=read(src)['selected']
    data={body:dataset_identity(Path(raw_directory).resolve(),body) for body in bodies}
    templates={}
    for body in bodies:
        for method in methods:
            record, = [r for r in records if (r['seed'],r['method'],r['env'])==(0,method,f'{body}maze-giant-navigate-v0')]
            flags=Path(record['artifacts'])/'flags.json'
            if sha(flags)!=record['flags_sha256']:
                raise ValueError(f'Wrong template flags: {flags}')
            local_teacher_source(record)
            run=flags.parent.parent/'run.json'
            templates[f'{body}/{method}']={**record,'template_run_sha256':sha(run),
                                          'template_runtime_sha256':sha(flags.parent/'reproducibility.json')}
    if 'point/gcivl' in templates:
        old=baseline_artifact(POINT_ARCHIVE)
        identity=read(old/'identity.json')
        verify=record_for('point','gcivl',templates['point/gcivl'],data['point'],old/'artifacts')
        for key in ('id','method','source_signature','seed','checkpoint_sha256','flags_sha256'):
            if identity[key]!=verify[key]:
                raise ValueError(f'Stitch reuse identity mismatch: {key}')
        for key,sub in [('train','train'),('official_validation','validation')]:
            if identity['dataset_identity'][key]['sha256']!=data['point'][sub]['sha256']:
                raise ValueError('Archived Stitch training data changed')
        if read(old/'artifacts/flags.json')['restore_path'] is not None:
            raise ValueError('Point GCIVL reuse must originate from scratch')
        write(root/'teachers/point/gcivl/result.json',{**verify,'reused':True,'identity_sha256':sha(old/'identity.json')})
    plan=dict(dataset_identity=data,templates=templates,origin=str(src),origin_sha256=sha(src),prepared_at=stamp())
    write(path,plan)
    return plan


def _resume(attempts, template, dataset):
    """Use a signed full-state checkpoint from the same registered condition."""
    best=None
    for previous in attempts:
        folder=previous/'artifacts'
        for side in folder.glob('checkpoint_[0-9]*.json'):
            info=read(side)
            meta=info['metadata']
            if (meta['environment'],meta['code_signature'],meta['seed'])!=(dataset,template['source_signature'],0):
                raise ValueError(f'Wrong resume identity at {side}')
            step=info['step']
            if step<FINAL and (best is None or step>best[0]) and sha(folder/info['file'])==info['sha256']:
                best=(step,folder)
    return best


def run(root, body, method, *, gpu='0', preflight_steps=None):
    """Run one registered method. Preflight uses a separate tree and evaluation stream."""
    root=Path(root).resolve()
    plan=read(root/'training_plan.json')
    template=plan['templates'][f'{body}/{method}']
    data=plan['dataset_identity'][body]
    preflight=preflight_steps is not None
    steps=preflight_steps if preflight else FINAL
    dataset=f'{body}maze-giant-stitch-v0'
    base=root/('preflight' if preflight else 'teachers')/body/method
    base.mkdir(parents=True,exist_ok=True)
    with (base/'training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        result=base/'result.json'
        if result.exists():
            completed=read(result)
            if completed['updates']!=steps or sha(completed['checkpoint'])!=completed['checkpoint_sha256']:
                raise ValueError('Completed output changed')
            return completed
        art=Path(template['artifacts'])
        if (sha(art.parent/'run.json')!=template['template_run_sha256'] or sha(art/'flags.json')!=template['flags_sha256']
                or sha(art/'reproducibility.json')!=template['template_runtime_sha256']):
            raise ValueError('Training template changed since registration')
        for part in data.values():
            if sha(part['path'])!=part['sha256']:
                raise ValueError(f"Dataset file changed: {part['path']}")
        attempts=sorted(base.glob('attempt_[0-9]*'))
        if attempts and (attempts[-1]/'artifacts/completion.json').exists():
            rec=record_for(body,method,template,data,attempts[-1]/'artifacts',steps=steps,preflight=preflight,gpu=gpu)
            write(result,{**rec,'reused':False,'attempt':str(attempts[-1])})
            return read(result)
        out=base/f'attempt_{len(attempts):03d}'
        out.mkdir()
        command,cwd,env=teacher_invocation(template,{'dataset':dataset},out)
        replacements={'dataset_dir':str(Path(data['train']['path']).parent)}
        if preflight:
            replacements.update(train_steps=steps,save_interval=steps,save_steps=steps,
                                log_interval=min(250,steps),eval_interval=steps+1,eval_tasks=1,eval_episodes=1,
                                eval_seed=2026112301)
        resume=None if preflight else _resume(attempts,template,dataset)
        if resume:
            replacements.update(restore_epoch=resume[0],restore_path=resume[1])
        command = [arg for arg in command if arg.split('=')[0].removeprefix('--') not in replacements]
        command += [f'--{k}={v}' for k,v in replacements.items()]
        env.update(CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_EGL_DEVICE_ID='0',
                   OGBENCH_DATASET_DIR=str(Path(data['train']['path']).parent),
                   XLA_PYTHON_CLIENT_PREALLOCATE='false',JAX_PLATFORMS='cuda,cpu')
        write(out/'invocation.json',dict(started=stamp(),method=method,body=body,steps=steps,preflight=preflight,
              template_run_sha256=template['template_run_sha256'],source_signature=template['source_signature'],
              command=command,cwd=str(cwd),environment=env,resume=str(resume) if resume else None))
        with (out/'stdout.log').open('a',buffering=1) as log:
            # A surviving trainer keeps its condition lock if the dispatcher exits first.
            process=subprocess.Popen(command,cwd=cwd,env={**os.environ,**env},stdout=log,
                                     stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            write(out/'worker.json',dict(pid=process.pid,gpu=str(gpu),started=stamp()))
            code=process.wait()
        write(out/'exit.json',dict(finished=stamp(),exit_code=code))
        if code:
            raise RuntimeError(f'Teacher exited {code}: {out}/stdout.log')
        rec=record_for(body,method,template,data,out/'artifacts',steps=steps,preflight=preflight,gpu=gpu)
        write(result,{**rec,'reused':False,'attempt':str(out)})
        return read(result)

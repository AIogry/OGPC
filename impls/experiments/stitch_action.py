"""Train and evaluate ACTION_G4 on the fixed PointMaze-Giant-Stitch protocol."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from impls.utils.baseline_support import read, sha, stamp, write
from impls.utils.ogpc_sources import local_teacher_source

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / 'configs/stitch_action.json'
CFG = read(CONFIG)
ROOT = REPO / CFG['run_root']
PYTHON = Path(sys.executable)


def previous_teacher():
    return read(REPO / CFG['teacher_reference'])['record']


def heldout_episodes(search_roots):
    """Inspect prior physical-episode ledgers, including historical checkpoint selection."""
    used = set()
    sources = []
    for base in search_roots:
        for name in ('records.json', 'eval_episodes.csv'):
            for p in sorted(base.rglob(name)):
                if p.is_relative_to(ROOT):
                    continue
                if name.endswith('.csv'):
                    with p.open() as f:
                        episodes = {int(r['episode']) for r in csv.DictReader(f) if r.get('episode','').isdigit()}
                else:
                    raw = read(p)
                    if isinstance(raw, dict):
                        raw = raw.get('records', [])
                    episodes = {int(r['episode']) for r in raw if isinstance(r, dict) and 'episode' in r}
                used.update(episodes)
                sources.append({'path': str(p), 'observed_episode_ids': sorted(episodes)})
    intervals = read(REPO / CFG['teacher_reference'])['historical_allocations']
    for lo, hi in intervals:
        used.update(range(lo, hi+1))
    if not sources:
        raise ValueError('No prior physical-episode ledgers found')
    first = CFG['episode_start_preferred']
    while any(k in used for k in range(first, first+CFG['episodes_per_task'])):
        first += 1
    write(ROOT/'episode_allocation_audit.json', {'prior_ledgers':sources,'previous_allocation_ranges':intervals,'selected_first':first})
    return first


def register():
    from zipfile import ZipFile
    ref = previous_teacher()
    flags = read(Path(ref['artifacts'])/'flags.json')
    raw = Path(flags['dataset_dir'])
    identity = {}
    for subset,suffix,n in [('train','',5000),('official_validation','-val',500)]:
        p = raw/(CFG['dataset']+suffix+'.npz')
        with ZipFile(p) as z:
            if z.testzip() is not None:
                raise ValueError(f'Corrupted archive {p}')
        with np.load(p,allow_pickle=False) as z:
            end = z['terminals'].astype(bool)
            if z['observations'].shape != (n*201,2) or z['actions'].shape != (n*201,2) or not end[-1] or not np.all(np.diff(np.r_[-1,np.flatnonzero(end)])==201) or not np.isfinite(z['observations']).all() or not np.isfinite(z['actions']).all():
                raise ValueError(f'Unexpected contents of {p}')
        identity[subset] = {'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'episodes':n,'transitions':200*n}
    source = local_teacher_source(ref)
    source_info = read(Path(ref['campaign'])/'campaign.json')['source']
    bad = [k for k,h in source_info['files'].items() if sha(source/k)!=h]
    if bad or source_info['code_signature']!=ref['source_signature']:
        raise ValueError(f'Teacher reference changed {bad}')
    existing = []
    roots = [REPO/'impls/exp/baseline', Path(ref['campaign']).parent]
    historical = os.environ.get('OGPC_BASELINE_ARTIFACTS', CFG.get('historical_evaluation_root'))
    if historical:
        roots.append(Path(historical))
    for p in (REPO/'impls/exp', Path(ref['campaign']).parents[1]):
        for f in p.rglob('flags.json'):
            if f.is_relative_to(ROOT):
                continue
            ff=read(f)
            if ff.get('env_name')==CFG['dataset'] and isinstance(ff.get('agent'),dict) and ff['agent'].get('agent_name')=='gcivl' and (f.parent/'params_1000000.pkl').exists():
                existing.append(str(f))
    if existing:
        raise ValueError(f'Check available stitch checkpoint {existing}')
    if (ROOT/'protocol.json').exists():
        raise FileExistsError('Already registered')
    ROOT.mkdir(parents=True,exist_ok=True)
    start = heldout_episodes(roots)
    def derive(x,*k):
        return int(np.random.SeedSequence([x,*k]).generate_state(1,dtype=np.uint32)[0])
    rows = [{'task':t,'episode':ep,'env_seed':derive(derive(derive(0,4),t),ep,0),
             'actor_seed':derive(derive(derive(0,4),t),ep,1)} for t in range(1,6) for ep in range(start,start+40)]
    write(ROOT/'episodes.json',rows)
    shutil.copyfile(REPO/CFG['design'],ROOT/'design.md')
    write(ROOT/'config.json',CFG)
    write(ROOT/'protocol.json',{'registered_at':stamp(),'design_sha256':sha(ROOT/'design.md'),'configuration_sha256':sha(CONFIG),
        'dataset_identity':identity,'raw_stitch_inventory':sorted(f.name for f in raw.glob('*stitch*.npz')),
        'teacher_source':str(source),'teacher_code_signature':ref['source_signature'],'teacher_source_files':source_info['files'],
        'reference_flags':str(Path(ref['artifacts'])/'flags.json'),'reference_flags_sha256':sha(Path(ref['artifacts'])/'flags.json'),
        'checkpoint_search_roots':[str(REPO/'impls/exp'),str(Path(ref['campaign']).parents[1])], 'existing_stitch_gcivl':existing,
        'evaluation_cohort_sha256':sha(ROOT/'episodes.json'),'first_episode':start,'last_episode':start+39,
        'contrasts':{'cross_sampling':'mixed_global - same_global','global_routing':'mixed_global - mixed_local',
        'action_distillation':'mixed_global - exact_global','overall':'mixed_global - native'},'bootstrap':'10,000 within-task paired resamples, shared indices across arms and student seeds. Conditional on this teacher and these student fits.',
        'validation':'No exact index pair in either validation table may occur in either training table. Final claims use physical rollouts.',
        'normalization':'Per-axis mean and standard deviation of stitch training observations; population standard deviation, matching prior student conventions.',
        'preflight':'One independent short reset/step sequence per interface before any formal evaluation; official cohort not used to select models.'})
    print(f'Registered {len(rows)} evaluation rows at {start} and two verified data identities.', flush=True)


def teacher_invocation(ref, cfg, out):
    """Reuse the frozen training flags, with code loaded only from this checkout."""
    original = read(Path(ref['artifacts']).parent / 'run.json')
    source = local_teacher_source(ref)
    _, unbuffered, entry, *flags = original['command']
    if unbuffered != '-u' or Path(entry) != Path(ref['source']) / 'impls/main.py':
        raise ValueError('Unexpected historical teacher invocation')
    flags = [
        '--run_dir=' + str(out / 'artifacts') if flag.startswith('--run_dir=') else
        '--env_name=' + cfg['dataset'] if flag == '--env_name=' + ref['env'] else flag
        for flag in flags
    ]
    command = [str(PYTHON), unbuffered, str(source / 'impls/main.py'), *flags]
    env = dict(original['runtime_environment'])
    env.update(PYTHONPATH=os.pathsep.join(map(str, (source, source / 'impls'))),
               CUDA_VISIBLE_DEVICES='1', MUJOCO_EGL_DEVICE_ID='1', MPLCONFIGDIR=str(out/'mplconfig'),
               PYTHONDONTWRITEBYTECODE='1', WANDB_CACHE_DIR=str(out/'wandb_cache'),
               WANDB_CONFIG_DIR=str(out/'wandb_config'), XDG_CACHE_HOME=str(out/'cache'))
    return command, source / 'impls', env


def teacher():
    ref = previous_teacher()
    protocol=read(ROOT/'protocol.json'); out=ROOT/'teacher';out.mkdir(exist_ok=True)
    cmd, cwd, env = teacher_invocation(ref, CFG, out)
    if sha(Path(protocol['dataset_identity']['train']['path'])) != protocol['dataset_identity']['train']['sha256']:
        raise ValueError('Training dataset changed')
    write(out/'invocation.json',{'command':cmd,'cwd': str(cwd),'environment':env,'source_version':ref['source_signature'],'start_time':stamp()})
    with (out/'stdout.log').open('a',buffering=1) as log:
        process=subprocess.Popen(cmd,cwd=cwd,env={**os.environ,**env},stdout=log,stderr=subprocess.STDOUT)
        write(out/'worker.json',{'pid':process.pid,'physical_gpu':1,'start_time':stamp()})
        code=process.wait()
    write(out/'exit.json',{'status':code,'end_time':stamp()})
    if code:
        raise RuntimeError(f'Teacher exited {code}. See {out}/stdout.log')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['register','teacher','prepare','cache-inputs','action-labels','train','cohort','preflight','evaluate','audit-inputs','report','dispatch'])
    parser.add_argument('--arm',choices=CFG['conditions']+CFG['references'])
    parser.add_argument('--seed',type=int,choices=CFG['student_seeds'])
    args=parser.parse_args()
    if args.stage in ('cohort','action-labels','preflight','evaluate','report'):
        os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID='1')
    elif args.stage=='train':
        os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='1',XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_FLAGS='--xla_gpu_deterministic_ops')
    if args.stage == 'prepare':
        from impls.utils.stitch_routes import prepare
        prepare(ROOT, CFG)
    elif args.stage in ('cache-inputs','action-labels','train'):
        from impls.utils import stitch_students as students
        if args.stage=='cache-inputs':students.prepare_cache(ROOT,CFG)
        elif args.stage=='action-labels':students.action_labels(ROOT,CFG)
        elif args.arm is not None and args.seed is not None:students.train(ROOT,CFG,args.arm,args.seed)
        else:parser.error('Student training requires --arm and --seed')
    elif args.stage=='dispatch':
        from impls.experiments.stitch_action_runner import dispatch
        dispatch(ROOT,CFG,REPO,PYTHON)
    elif args.stage=='report':
        from impls.evaluation.stitch_action_analysis import finalize
        finalize(ROOT,CFG)
    elif args.stage=='audit-inputs':
        from impls.evaluation.stitch_action_analysis import audit_inputs
        audit_inputs(ROOT,CFG)
    elif args.stage in ('cohort','preflight','evaluate'):
        from impls.evaluation import stitch_action as evaluation
        if args.stage=='cohort':evaluation.cohort(ROOT,CFG)
        elif args.arm is not None:
            getattr(evaluation,args.stage)(ROOT, CFG, arm=args.arm, seed=args.seed or 0)
        else:parser.error('Specify --arm')
    else:
        {'register':register,'teacher':teacher}[args.stage]()

if __name__=='__main__':
    main()

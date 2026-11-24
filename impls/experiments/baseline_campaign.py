"""Frozen task-scale evaluation and matched native baseline training campaigns."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from impls.experiments.point_ant_dispatch import Job, run_wave, snapshot
from impls.experiments.stitch_action_runner import dispatcher_lock
from impls.utils.baseline_support import baseline_artifact, read, sha, stamp, write
from impls.utils.ogpc_sources import local_teacher_source

REPO = Path(__file__).resolve().parents[2]


def register(root, config):
    cfg = read(config)
    stitch = cfg['study_kind']=='stitch_baselines'
    if stitch:
        cfg = {**read(REPO/cfg['local_config']),**cfg}
        cfg['local_root'] = str((REPO/cfg['local_root']).resolve())
    archive = baseline_artifact(cfg['inventory'])
    known = read(archive)['selected']
    records = []
    for body in cfg['bodies']:
        for method in cfg['methods']:
            for seed in cfg['seeds']:
                name = f'{method}__{body}maze-giant-navigate-v0__s{seed}'
                r, = [item for item in known if item['id']==name]
                cp = Path(r['checkpoint'])
                flags = Path(r['artifacts'])/'flags.json'
                metadata = read(cp.with_name('checkpoint_1000000.json'))
                f = read(flags)
                if (sha(cp)!=r['checkpoint_sha256'] or sha(flags)!=r['flags_sha256']
                    or metadata['sha256']!=r['checkpoint_sha256']
                    or (f['env_name'],f['seed'],f['agent']['agent_name'])!=(r['env'],seed,method)):
                    raise ValueError(f'Checkpoint identity does not match {name}')
                records.append(r)
    unique_sources = {r['source_signature']:r for r in records}
    for r in unique_sources.values():
        local_teacher_source(r)
    root.mkdir(parents=True,exist_ok=False)
    cfg['run_root'] = str(root)
    cfg['worker_command'] = 'baseline-study'
    if stitch:
        cfg.update(gpu_stages=['profile','train'],exclusive_gpu_body='humanoid')
    write(root/'config.json',cfg)
    shutil.copy2(REPO/cfg['design'],root/'plan.md')
    write(root/'inventory.json',dict(selected=records,source=str(archive),sha256=sha(archive)))
    write(root/'protocol.json',dict(
        registered_at=stamp(),study_kind=cfg['study_kind'],plan_sha256=sha(root/'plan.md'),
        config_sha256=sha(root/'config.json'),inventory_sha256=sha(root/'inventory.json'),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        checkpoint_step=1000000,bootstrap_replicates=cfg['bootstrap_replicates']))
    write(root/'status.json',dict(status='registered',at=stamp(),verified_checkpoints=len(records)))
    print(f'Registered {root} with {len(records)} verified input checkpoints.',flush=True)


def checked_config(root):
    protocol = read(root/'protocol.json')
    for name,field in [('plan.md','plan_sha256'),('config.json','config_sha256'),('inventory.json','inventory_sha256')]:
        if sha(root/name)!=protocol[field]:
            raise ValueError(f'Registered {name} changed')
    return read(root/'config.json')


def stage_source(root, name):
    stage = root/'stages'/name
    stage.mkdir(parents=True,exist_ok=True)
    versions = sorted(stage.glob('attempt_*'))
    attempt = stage/f'attempt_{len(versions):03d}'
    attempt.mkdir()
    source = snapshot(attempt)
    write(attempt/'dispatch.json',dict(at=stamp(),source_manifest_sha256=sha(source/'manifest.json'),
                              previous_attempt=versions[-1].name if versions else None,python=sys.executable))
    return source,attempt


@contextmanager
def measure_gpu(root,cfg,attempt):
    stop=threading.Event()
    samples=[]
    def run():
        while not stop.is_set():
            try:
                gpu = subprocess.check_output(['nvidia-smi','--id='+cfg['gpu_uuid'],
                    '--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits'],text=True)
                used,free = map(int,gpu.strip().split(','))
                compute = subprocess.check_output(['nvidia-smi','--id='+cfg['gpu_uuid'],
                    '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
                owners = []
                for line in compute.splitlines():
                    fields=line.split(',')
                    if len(fields)==2 and fields[0].strip().isdigit():
                        pid=int(fields[0])
                        stat=Path(f'/proc/{pid}/status')
                        try:
                            rss=next((int(s.split()[1]) for s in stat.read_text().splitlines() if s.startswith('VmRSS:')),None)
                        except OSError:
                            rss=None
                        owners.append(dict(pid=pid,memory_mib=fields[1].strip(),rss_kib=rss))
                memory = next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
                samples.append(dict(at=stamp(),gpu_used_mib=used,gpu_free_mib=free,memory_available_kib=memory,compute=owners))
            except (OSError,ValueError,subprocess.SubprocessError) as error:
                samples.append(dict(at=stamp(),error=str(error)))
            stop.wait(2)
    t = threading.Thread(target=run,daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join()
        write(attempt/'gpu_telemetry.json',samples)


def train_campaign(root,cfg):
    from impls.utils.baseline_stitch_training import prepare

    prepare(root,cfg['bodies'],cfg['methods'],cfg['raw_directory'])
    source,attempt = stage_source(root,'training')
    preflight = [Job(('profile','humanoid','coghp')),Job(('profile','ant','crl'))]
    gate = root/'preflight/double_process.json'
    if not gate.exists():
        with measure_gpu(root,cfg,attempt):
            run_wave(root,source,preflight,cfg,'two-process GPU0 preflight')
        samples = read(attempt/'gpu_telemetry.json')
        pids = set()
        for job in preflight:
            folder = root/'workers'/job.name
            p = folder/read(folder/'completed.json')['attempt']/'invocation.json'
            pids.add(read(p)['pid'])
        # The Python study worker execs a trainer as a child; its PID and the native
        # worker PID are both saved. This check requires simultaneous GPU clients.
        for job in preflight:
            _,body,method = job.args
            for f in (root/'preflight'/body/method).glob('attempt_*/worker.json'):
                pids.add(read(f)['pid'])
        overlap = [s for s in samples if len(pids & {p['pid'] for p in s.get('compute',[])})>=2]
        if not overlap:
            raise RuntimeError('No concurrent training clients were captured in the GPU0 preflight telemetry')
        write(gate,dict(passed=True,at=stamp(),report=str(attempt/'gpu_telemetry.json'),pids=sorted(pids),
            overlap_samples=len(overlap),peak_gpu_used_mib=max(s['gpu_used_mib'] for s in overlap),
            peak_combined_trainer_rss_kib=max(sum((p['rss_kib'] or 0) for p in s['compute'] if p['pid'] in pids) for s in overlap),
            min_host_available_kib=min(s['memory_available_kib'] for s in overlap)))
    jobs = [Job(('train',body,method)) for method in cfg['methods'] for body in ('humanoid','point','ant')]
    run_wave(root,source,jobs,cfg,'Giant-Stitch million-update training')
    write(root/'training_complete.json',dict(at=stamp(),jobs=len(jobs)))
    write(root/'status.json',dict(status='training_completed',at=stamp(),jobs=len(jobs)))


def complete_eval(root,cfg,source):
    records = read(root/'inventory.json')['selected']
    jobs = []
    if cfg['study_kind']=='giant_scale':
        run_wave(root,source,[Job(('prepare-bank',))],cfg,'freeze Giant scale task banks')
        model_ids = [r['id'] for r in records]
        # Smoke each source/body through the same eval path on one fixed task.
        smoke = [Job(('probe',r['id'],'medium')) for r in records
                 if r['seed']==0 and r['method'] in ('coghp','mqe')]
        run_wave(root,source,smoke,cfg,'native Giant scale preflight')
        run_wave(root,source,[Job(('eval',ident,'medium')) for ident in model_ids],cfg,'Medium scale')
        run_wave(root,source,[Job(('choose-scales',))],cfg,'register follow-up scale decisions')
        follow = read(root/'scale_decisions.json')
        jobs = [Job(('eval',ident,follow[ident])) for ident in model_ids]
    else:
        if not (root/'training_complete.json').is_file():
            raise ValueError('Stitch training ledger must complete before final scoring')
        run_wave(root,source,[Job(('allocate',))],cfg,'freeze official Giant cohort')
        stitch=[read(root/'teachers'/body/method/'result.json') for body in cfg['bodies'] for method in cfg['methods']]
        write(root/'stitch_inventory.json',dict(selected=stitch))
        smoke=[Job(('probe',r['id'],'official')) for r in stitch if r['method'] in ('coghp','mqe')]
        run_wave(root,source,smoke,cfg,'native Stitch preflight')
        jobs = [Job(('eval',r['id'],'official')) for r in [*records,*stitch]]
        jobs.extend(Job(('eval',r['id'],'medium')) for r in stitch)
    run_wave(root,source,jobs,cfg,'final paired evaluations')
    run_wave(root,source,[Job(('report',))],cfg,'verified report')
    write(root/'status.json',dict(status='completed',at=stamp(),report='FINDINGS.md'))


def evaluate_job(root,cfg,model,bank,probe=False):
    from impls.evaluation.giant_tasks import evaluate

    inventory = [root/'inventory.json',root/'stitch_inventory.json']
    candidates = [r for f in inventory if f.is_file() for r in read(f)['selected'] if r['id']==model]
    if not candidates and cfg['study_kind']=='stitch_baselines':
        method,env,seed = model.split('__')
        body = env.split('maze-',1)[0]
        if method not in cfg['methods'] or body not in cfg['bodies'] or seed!='s0':
            raise ValueError(f'Unregistered Stitch evaluation {model}')
        ready = read(root/'teachers'/body/method/'result.json')
        if (ready['id'],ready['env'],ready['updates']) != (model,f'{body}maze-giant-stitch-v0',1000000):
            raise ValueError(f'Wrong Stitch checkpoint for {model}')
        candidates = [ready]
    record, = candidates
    path = root/('evaluation_preflight' if probe else 'evaluations')/model/bank
    output = path/f"attempt_{len(list(path.glob('attempt_*'))):03d}"
    output.mkdir(parents=True,exist_ok=False)
    local_root=Path(cfg.get('local_root',root))
    summary = evaluate(root,record,bank,output,bank_root=local_root,episodes_root=root,preflight=probe)
    cp=Path(record['checkpoint'])
    rec=output/'records.json'
    write(path/'result.json',dict(attempt=output.name,records=str(rec.relative_to(root)),records_sha256=sha(rec),
          summary=str((output/'summary.json').relative_to(root)),summary_sha256=sha(output/'summary.json'),
          episodes=summary['episodes'],successes=summary['successes'],checkpoint=str(cp),
          checkpoint_sha256=sha(cp),checkpoint_step=1000000,scope=bank,model_id=model,
          protocol_sha256=sha(root/'protocol.json')))


def evaluate_official_controls(root, cfg):
    """Evaluate the frozen Navigate controls while Stitch weights are training."""
    if cfg['study_kind']!='stitch_baselines':
        raise ValueError('Official controls require a registered paired campaign')
    state = root/'official_controls_status.json'
    with (root/'official_controls.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source,_=stage_source(root,'official_controls')
        nav = read(root/'inventory.json')['selected']
        control_cfg = {**cfg,'cpu_workers':2,'gpu_workers':0,'status_file':state.name}
        try:
            run_wave(root,source,[Job(('allocate',))],control_cfg,'official paired cohort')
            smoke = [Job(('probe',r['id'],'official')) for r in nav if r['method'] in ('coghp','mqe')]
            run_wave(root,source,smoke,control_cfg,'official Navigate preflight')
            run_wave(root,source,[Job(('eval',r['id'],'official')) for r in nav],
                     control_cfg,'official Navigate controls')
        except BaseException as err:
            write(state,dict(status='interrupted',at=stamp(),error=str(err)))
            raise
        write(state,dict(status='completed',at=stamp(),jobs=len(nav)))


def ready_stitch_models(root,cfg):
    ready = []
    for body in cfg['bodies']:
        for method in cfg['methods']:
            p = root/'teachers'/body/method/'result.json'
            if p.is_file():
                r = read(p)
                expected = (f'{body}maze-giant-stitch-v0',method,0,1000000,'completed')
                if (r['env'],r['method'],r['seed'],r['updates'],r['status']) != expected:
                    raise ValueError(f'Invalid trained checkpoint identity {p}')
                ready.append(r['id'])
    return ready


def ready_evaluation_source(root):
    """Keep paired rollout workers on the source used for earlier ready weights."""
    attempts = sorted((root/'stages/ready_stitch').glob('attempt_*'))
    for attempt in reversed(attempts):
        registration = attempt/'dispatch.json'
        manifest = attempt/'source/manifest.json'
        if not (registration.is_file() and manifest.is_file()):
            continue
        if sha(manifest)!=read(registration)['source_manifest_sha256']:
            raise ValueError(f'Frozen evaluation manifest changed at {attempt}')
        return snapshot(attempt)
    return stage_source(root,'ready_stitch')[0]


def evaluate_ready_stitch(root,cfg,*,follow=False):
    """Dispatch verified million-step weights without holding the GPU queue lock."""
    if cfg['study_kind']!='stitch_baselines':
        raise ValueError('Ready-weight evaluation requires a registered Stitch campaign')
    state = root/'ready_stitch_status.json'
    with (root/'ready_stitch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source=ready_evaluation_source(root)
        manifest_sha=sha(source/'manifest.json')
        expected=len(cfg['bodies'])*len(cfg['methods'])
        verified=set()
        eval_cfg={**cfg,'cpu_workers':1,'gpu_workers':0,'status_file':state.name}
        try:
            run_wave(root,source,[Job(('allocate',))],eval_cfg,'official cohort')
            while True:
                ready=ready_stitch_models(root,cfg)
                pending=[model for model in ready if model not in verified]
                jobs=[Job(('eval',model,bank),(Job(('probe',model,bank)).name,))
                      for model in pending for bank in ('official','medium')]
                if jobs:
                    probes=[Job(('probe',job.args[1],job.args[2])) for job in jobs]
                    run_wave(root,source,[*probes,*jobs],eval_cfg,'ready Stitch checkpoint evaluations')
                    verified.update(pending)
                state_info=dict(at=stamp(),models=sorted(verified),jobs=2*len(verified),expected_models=expected,
                                pid=os.getpid(),source=str(source),source_manifest_sha256=manifest_sha)
                if not follow or len(verified)==expected:
                    write(state,dict(status='completed',**state_info))
                    return
                trainer=read(root/'status.json')
                if trainer['status'] in ('interrupted','failed'):
                    raise RuntimeError(f'Stitch training stopped: {trainer}')
                pid=trainer.get('pid')
                if pid is None:
                    if len(ready_stitch_models(root,cfg))==expected:
                        continue
                    raise RuntimeError('No live Stitch trainer was registered for the remaining weights')
                try:
                    os.kill(int(pid),0)
                except ProcessLookupError:
                    latest=ready_stitch_models(root,cfg)
                    if len(latest)==expected:
                        continue
                    raise RuntimeError('Stitch trainer exited with missing weight receipts') from None
                except PermissionError:
                    pass  # A denied liveness probe still identifies a live process.
                write(state,dict(status='waiting_for_weights',**state_info))
                time.sleep(30)
        except BaseException as err:
            write(state,dict(status='interrupted',at=stamp(),error=str(err)))
            raise


def worker(root,stage,*args):
    cfg=checked_config(root)
    if stage in ('train','profile'):
        from impls.utils.baseline_stitch_training import run
        run(root,*args,gpu=cfg['gpu_uuid'],preflight_steps=cfg['gpu_preflight_steps'] if stage=='profile' else None)
    elif stage=='prepare-bank':
        from impls.evaluation.giant_tasks import prepare_bank
        prepare_bank(root)
    elif stage=='allocate':
        from impls.evaluation.giant_tasks import prepare_official
        prepare_official(root)
    elif stage in ('eval','probe'):
        evaluate_job(root,cfg,*args,probe=stage=='probe')
    elif stage=='choose-scales':
        from impls.evaluation.baseline_campaign_report import choose_scales
        write(root/'scale_decisions.json',choose_scales(root))
    elif stage=='report':
        from impls.evaluation.baseline_campaign_report import report
        report(root)
    else:
        raise ValueError(f'Unknown worker phase {stage}')


def main(action,root,config,job,phase):
    if action=='prepare':
        return register(root,config)
    if action=='status':
        print((root/'status.json').read_text(),end='')
        return
    if action=='worker':
        return worker(root,*json.loads(job))
    cfg=checked_config(root)
    if action=='execute' and phase=='official-controls':
        return evaluate_official_controls(root,cfg)
    if action=='execute' and phase in ('ready-stitch','ready-stitch-follow'):
        return evaluate_ready_stitch(root,cfg,follow=phase.endswith('-follow'))
    with dispatcher_lock(root):
        try:
            if action=='report':
                return worker(root,'report')
            if action!='execute':
                raise ValueError('Campaign supports prepare, execute, status and report')
            if cfg['study_kind']=='stitch_baselines' and phase in (None,'train'):
                train_campaign(root,cfg)
            if phase!='train':
                source,_=stage_source(root,'evaluation')
                complete_eval(root,cfg,source)
        except BaseException as error:
            write(root/'status.json',dict(status='interrupted',at=stamp(),error=str(error)))
            raise

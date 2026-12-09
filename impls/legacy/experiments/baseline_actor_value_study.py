"""Registered Round 5 actor/value study with a predecessor resource gate."""
import argparse
from collections import Counter, defaultdict
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from impls.runtime.artifacts import baseline_artifact, worker_source, worker_pythonpath, use_local_diagnostics, freeze_diagnostics
from impls.runtime.artifacts import read, write, sha, stamp, status, dependencies
from impls.legacy.agents.baseline_actor_value import arms_for

PROJECT = Path(__file__).resolve().parents[3]
CONFIG = PROJECT/'configs/legacy/baseline_mechanisms/baseline_actor_value_study.json'
FILES = ['scripts/legacy/navigation/navigation.py', 'configs/legacy/baseline_mechanisms/baseline_actor_value_study.json',
    'impls/experiments/__init__.py', 'impls/legacy/experiments/baseline_actor_value_study.py',
    'impls/legacy/agents/baseline_actor_value.py', 'impls/legacy/utils/baseline_actor_value_training.py',
    'impls/runtime/sources.py', 'impls/runtime/artifacts.py', 'impls/legacy/utils/baseline_training.py',
    'impls/legacy/evaluation/baseline_interventions.py', 'impls/legacy/evaluation/baseline_verify.py',
    'tests/legacy/test_baseline_actor_value.py', 'docs/experiments/baseline_actor_value_study_20261116.md']


def predecessor_campaign(config):
    target = baseline_artifact(config['wait_for_campaign']).resolve()
    if config.get('predecessor_parent'):
        parent = baseline_artifact(config['predecessor_parent']).resolve()
        active = parent / 'active_attempt.json'
        if active.is_file():
            target = baseline_artifact(read(active)['root']).resolve()
        if not target.is_relative_to(parent):
            raise ValueError('Predecessor escaped registered campaign')
    return target


def spec(kind, job, condition='', split='', **kw):
    return {'id': '__'.join(str(x) for x in (kind, job, condition, split) if x),
            'kind': kind, 'job': job, 'condition': condition, 'split': split, 'requires': [], **kw}


def training_jobs(record, arm, cfg, split='pilot'):
    t = spec('train', record['id'], arm, steps=cfg['fine_tune_steps'])
    result = [t]
    for step in cfg['training_milestones']:
        result.append(spec('eval', record['id'], arm, f'{split}_{step}', evaluation_split=split,
            trained_job=t['id'], checkpoint_step=step, requires=[t['id']]))
    return result


def prepare(config, root=None):
    cfg = read(config); root = Path(root or PROJECT / cfg['run_root']).resolve()
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True); source = root/'source'; source.mkdir()
    for rel in FILES:
        dst = source/rel; dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT/rel, dst)
    freeze_diagnostics(source)
    write(root/'source_manifest.json', {p.relative_to(source).as_posix(): sha(p) for p in source.rglob('*') if p.is_file()})
    use_local_diagnostics()
    from diagnostics.inventory import inventory
    cfg['run_root'] = str(root)
    cfg['methods_by_env'] = {e: cfg['methods'] for e in cfg['environments']}
    records = inventory(cfg, root)
    # Every architecture plus full-body hierarchical and multi-step shape checks.
    preflight_records = [r for r in records if r['seed'] == 0 and
        (r['env'].startswith('point') or (r['method'] in ('coghp', 'gciql', 'ota') and not r['env'].startswith('point')))]
    jobs = [spec('preflight', r['id']) for r in preflight_records]
    preflights = [j['id'] for j in jobs]
    for env in cfg['environments']:
        for method in cfg['methods']:
            r = next(r for r in records if r['seed'] == 0 and r['env'] == env and r['method'] == method)
            jobs.append(spec('eval', r['id'], 'native', 'pilot', evaluation_split='pilot'))
            for arm in arms_for(method):
                jobs.extend(training_jobs(r, arm, cfg))
    write(root/'jobs.json', jobs)
    write(root/'campaign.json', {'created_at': stamp(), 'authorization': 'User explicitly requested Round5 actor/value analysis and GPU1 training on Point/Ant/Humanoid giant.',
        'source_manifest_sha256': sha(root/'source_manifest.json'), 'config_sha256': sha(root/'config.json'),
        'models': len(records), 'initial_jobs': len(jobs), 'preflight_jobs': len(preflights),
        'initial_training_jobs': sum(j['kind']=='train' for j in jobs),
        'initial_training_updates': sum(j.get('steps', 0) for j in jobs),
        'preflight_gate': preflights, 'predecessor': cfg['wait_for_campaign']})
    status(root, 'prepared', jobs=len(jobs))
    return root


def worker(root, ident):
    root = Path(root); dependencies(root)
    j = next(j for j in read(root/'jobs.json') if j['id'] == ident)
    out = root/'jobs'/ident; out.mkdir(parents=True, exist_ok=False)
    status(out, 'running', stage='loading'); write(out/'job.json', j)
    try:
        if j['kind'] in ('train', 'preflight'):
            if read(root/'config.json').get('study_kind')=='head_weight_isolation':
                from impls.legacy.utils.baseline_weight_isolation import train, preflight
            elif read(root/'config.json').get('study_kind')=='planner_value_supervision':
                if j['kind']!='preflight':raise ValueError('Planner study has no RL continuation workers')
                from impls.legacy.utils.planner_value_supervision import preflight
            else:
                from impls.legacy.utils.baseline_actor_value_training import train, preflight
            if j['kind'] == 'preflight':
                preflight(root, j['job'], out)
            else:
                train(root, j['job'], j['condition'], out, j['steps'])
        elif j['kind']=='planner':
            from impls.legacy.networks.baseline_planner import train_planner
            weighted=j['condition'].endswith('_awr');base=j['condition'][:-4] if weighted else j['condition']
            weight_file=root/'weights'/f"seed{j['seed']}.npz" if weighted else None
            train_planner(root,base,j['seed'],out,j['steps'],weights_path=weight_file)
        else:
            from impls.legacy.evaluation.baseline_interventions import evaluate
            cp = root/'jobs'/j['trained_job']/f"checkpoint_{j['checkpoint_step']}.pkl" if j.get('trained_job') else None
            planner=root/'jobs'/j['planner_job']/'planner.pkl' if j.get('planner_job') else None
            evaluate(root, j['job'], 'planner' if planner else 'native', out, j['evaluation_split'], trained=cp,planner=planner)
    except BaseException as error:
        status(out, 'failed', error=repr(error), numerical_failure=isinstance(error, FloatingPointError), traceback=traceback.format_exc())
        raise


def report(root, paired=False):
    root = Path(root); jobs = read(root/'jobs.json'); rows = []; counts = Counter()
    models = {r['id']: r for r in read(root/'inventory.json')['selected']}
    for j in jobs:
        out = root/'jobs'/j['id']
        state = read(out/'status.json')['status'] if (out/'status.json').exists() else 'queued'
        counts[state] += 1
        if state == 'completed' and j['kind'] == 'eval':
            s = read(out/'summary.json')
            rows.append({**j, 'success': s['success_rate'], 'episodes': s['episodes']})
    write(root/'analysis/aggregate.json', {'updated_at': stamp(), 'status_counts': dict(counts), 'evaluations': rows,
        'physical_episodes': sum(r['episodes'] for r in rows)})
    if paired:
        pairs = []; cache = {}
        def get(ident):
            if ident not in cache:
                path = root/'jobs'/ident/'records.json'
                cache[ident] = {(r['task'], r['episode']): r for r in read(path)} if path.exists() else None
            return cache[ident]
        for r in rows:
            if not r.get('trained_job'): continue
            references = [('native', r['evaluation_split']), ('joint', r['split'])]
            if r['condition']=='high_actor_unit': references.append(('high_actor_only',r['split']))
            if r['condition']=='low_actor_unit': references.append(('low_actor_only',r['split']))
            if r['condition'] in ('actor_unweighted', 'actor_bc_tenth', 'actor_bc_tenfold', 'high_actor_only', 'value_then_actor'):
                references.append(('actor_only', r['split']))
            # Staging gets25k actor updates at50k: also compare to25k actor-only.
            if r['condition'] == 'value_then_actor' and r['checkpoint_step'] == read(root/'config.json')['fine_tune_steps']:
                references.append(('actor_only', f"{r['evaluation_split']}_{r['checkpoint_step']//2}"))
            a = get(r['id'])
            for reference, split in references:
                ident = spec('eval', r['job'], reference, split)['id']; b = get(ident)
                if ident == r['id'] or b is None: continue
                if a.keys() != b.keys(): raise ValueError('Unpaired episode sets')
                for k in a:
                    if any(a[k][f] != b[k][f] for f in ('initial_state', 'goal', 'env_seed', 'actor_seed')):
                        raise ValueError('Unpaired environment/actor randomness')
                before = sum(x['success'] for x in b.values())/len(b)
                model = models[r['job']]
                pairs.append({'method': model['method'], 'environment': model['env'], 'seed': model['seed'],
                    'arm': r['condition'], 'split': r['evaluation_split'], 'step': r['checkpoint_step'],
                    'reference': reference, 'reference_split': split, 'reference_success': before,
                    'success': r['success'], 'gain_pp': 100*(r['success']-before),
                    'rescued': sum(a[k]['success'] and not b[k]['success'] for k in a),
                    'harmed': sum(b[k]['success'] and not a[k]['success'] for k in a)})
        write(root/'analysis/paired_comparisons.json', {'updated_at': stamp(), 'comparisons': pairs,
            'scope': 'Each row is one trained seed. Pilot and confirmation separate; original and continuation references both reported. Same giant maps.'})
    title=read(root/'config.json').get('report_title','第五轮：RL 自身的 actor/value 学习')
    lines = ['# '+title, '', f'更新：{stamp()}；状态：{dict(counts)}。', '',
        '使用原离线数据与原网络；没有路线教师。25k 中点和50k终点分别评估。value_then_actor 的中点只更新了价值，终点共训练25k价值、25k策略。', '',
        '| 模型 | 条件 | 阶段 | 回合 | 成功率 |', '|---|---|---|---:|---:|']
    for r in rows:
        lines.append(f"| {r['job']} | {r['condition']} | {r['split']} | {r['episodes']} | {100*r['success']:.1f}% |")
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return dict(counts)


def promotions(root):
    root = Path(root); cfg = read(root/'config.json'); jobs = read(root/'jobs.json')
    records = read(root/'inventory.json')['selected']; known = {j['id'] for j in jobs}; added = []; decisions = []
    def add(j):
        if j['id'] not in known: added.append(j); known.add(j['id'])
    def rate(r, arm):
        split = 'pilot' if arm == 'native' else f"pilot_{cfg['fine_tune_steps']}"
        out = root/'jobs'/spec('eval', r['id'], arm, split)['id']
        if not (out/'status.json').exists() or read(out/'status.json')['status'] != 'completed': return None
        return read(out/'summary.json')['success_rate']
    for r in records:
        if r['seed'] != 0: continue
        original, joint = rate(r, 'native'), rate(r, 'joint'); candidates = []
        if original is not None and joint is not None:
            for arm in arms_for(r['method'])[1:]:
                s = rate(r, arm)
                if s is not None and min(s-original, s-joint) >= cfg['training_promotion_gain_pp']/100-1e-12:
                    candidates.append((min(s-original, s-joint), arm, s))
        chosen = sorted(candidates, reverse=True)[:1]
        confirm = set(cfg['mandatory_confirmation_arms']) if r['method'] in cfg['mandatory_confirmation_methods'] else set()
        if chosen: confirm.update(['joint', 'actor_only', chosen[0][1]])
        decisions.append({'model': r['id'], 'original': original, 'joint': joint, 'candidates': candidates,
            'selected': chosen, 'confirmation_arms': sorted(confirm)})
        for seed in cfg['training_seeds']:
            rr = next(x for x in records if x['method']==r['method'] and x['env']==r['env'] and x['seed']==seed)
            if confirm:
                add(spec('eval', rr['id'], 'native', 'confirmation', evaluation_split='confirmation'))
            for arm in sorted(confirm):
                for j in training_jobs(rr, arm, cfg, 'confirmation'): add(j)
    write(root/'promotion_decisions.json', {'decided_at': stamp(), 'rule': cfg['confirmation_rule'], 'decisions': decisions, 'new_jobs': len(added)})
    write(root/'jobs.json', jobs+added)


def identity(pid):
    fields = (Path('/proc')/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'start_ticks': int(fields[19])}


def alive(item):
    try:
        state = (Path('/proc')/str(item['pid'])/'stat').read_text().rsplit(')', 1)[1].split()[0]
        return state != 'Z' and identity(item['pid']) == {k: item[k] for k in ('pid', 'start_ticks')}
    except (FileNotFoundError, ProcessLookupError): return False


def gpu_processes(cfg):
    rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    return {int(r.split(',')[1]) for r in rows.splitlines() if r.split(',')[0].strip() == cfg['gpu_uuid']}


def child_environment(root, cpu):
    cfg = read(Path(root)/'config.json'); env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='' if cpu else cfg['gpu_uuid'], JAX_PLATFORMS='cpu' if cpu else 'cuda',
        XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_PYTHON_CLIENT_MEM_FRACTION='.40',
        XLA_FLAGS='--xla_gpu_deterministic_ops', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MUJOCO_GL='egl', MUJOCO_EGL_DEVICE_ID=str(cfg['physical_gpu']),
        PYTHONHASHSEED='0', PYTHONPATH=worker_pythonpath())
    return env


def execute(root):
    root = Path(root); cfg = read(root/'config.json'); dependencies(root)
    if sha(root/'config.json')!=read(root/'campaign.json')['config_sha256']:
        raise ValueError('Registered campaign configuration changed')
    lock = (root/'launcher.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    hardware = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
    if not any(x.strip().startswith(str(cfg['physical_gpu'])+',') and cfg['gpu_uuid'] in x for x in hardware.splitlines()):
        raise ValueError('Authorized GPU identity changed')
    start = time.monotonic()
    while True:
        predecessor = predecessor_campaign(cfg)
        previous = read(predecessor/'launcher.json')
        terminal = previous['status'] in ('completed', 'completed_with_failures')
        dispatch = read(predecessor/'launcher_dispatch.json')
        predecessor_alive = alive(dispatch) if 'pid' in dispatch else any(alive(j) for j in previous.get('live', []))
        busy = gpu_processes(cfg)
        if terminal and not predecessor_alive and not busy: break
        write(root/'launcher.json', {'status': 'waiting_for_predecessor', 'updated_at': stamp(),
            'launcher': identity(os.getpid()), 'predecessor': str(predecessor), 'predecessor_status': previous['status'],
            'predecessor_finished': previous.get('finished'), 'predecessor_queued': previous.get('queued'),
            'gpu_processes': sorted(busy), 'live': [], 'elapsed_seconds': time.monotonic()-start})
        time.sleep(20)
    write(root/'resource_gate.json', {'passed_at': stamp(), 'predecessor': previous, 'gpu_processes': [], 'gpu_uuid': cfg['gpu_uuid']})
    if cfg.get('reuse_matching_controls'):
        from impls.legacy.utils.baseline_weight_isolation import reuse_controls
        reuse_controls(root,predecessor)
    (root/'logs').mkdir(exist_ok=True); live = []; promoted = bool(cfg.get('fixed_job_matrix')) or (root/'promotion_decisions.json').exists()
    try:
        while True:
            jobs = read(root/'jobs.json'); finished = set(); failed = set()
            for proc, j in live[:]:
                if proc.poll() is not None:
                    out = root/'jobs'/j['id']
                    if not (out/'status.json').exists() or read(out/'status.json')['status'] == 'running':
                        status(out, 'failed', error=f'Worker exited {proc.returncode} without terminal status')
                    live.remove((proc, j))
            for j in jobs:
                p = root/'jobs'/j['id']/'status.json'
                if p.exists():
                    s = read(p)['status']
                    if s == 'completed': finished.add(j['id'])
                    elif s in ('failed', 'blocked_dependency'): failed.add(j['id'])
            gate = set(read(root/'campaign.json')['preflight_gate'])
            if gate & failed:
                raise RuntimeError('Executable preflight failed; formal training is blocked')
            active = {j['id'] for _, j in live}
            queued = [j for j in jobs if j['id'] not in finished|failed|active]
            for j in queued[:]:
                if any(d in failed for d in j['requires']):
                    status(root/'jobs'/j['id'], 'blocked_dependency', requires=j['requires']); failed.add(j['id']); queued.remove(j)
            for cpu, capacity in ((False, cfg['gpu_workers']), (True, cfg['cpu_workers'])):
                used = sum((j['kind']=='eval') == cpu for _, j in live)
                ready = [j for j in queued if (j['kind']=='eval') == cpu and all(d in finished for d in j['requires'])
                         and (j['kind']=='preflight' or gate <= finished)]
                foreign = gpu_processes(cfg) - {p.pid for p, _ in live} if not cpu else set()
                for j in ready[:max(0, capacity-used)]:
                    if not cpu:
                        if foreign: break
                        memory = subprocess.check_output(['nvidia-smi', '--id='+cfg['gpu_uuid'], '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
                        if int(memory.strip()) < 5000: break
                    out = root/'jobs'/j['id']
                    if out.exists(): raise RuntimeError(f'Stale incomplete output requires review: {out}')
                    taken = {x['slot'] for _, x in live if (x['kind']=='eval') == cpu}
                    slot = next(s for s in range(capacity) if s not in taken)
                    available = sorted(os.sched_getaffinity(0)); total = cfg['cpu_workers']+cfg['gpu_workers']
                    affinity = available[(slot+cfg['gpu_workers'] if cpu else slot)::total]
                    command = ['taskset', '-c', ','.join(map(str, affinity)), sys.executable, '-u',
                        str(worker_source()/'scripts/legacy/navigation/navigation.py'), 'actor-value-study', 'worker', '--root', str(root), '--job', j['id']]
                    with (root/'logs'/f"{j['id']}.log").open('xb') as stream:
                        proc = subprocess.Popen(command, env=child_environment(root, cpu), cwd=worker_source(),
                            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    live.append((proc, {**j, 'slot': slot, **identity(proc.pid), 'command': command})); queued.remove(j)
                    print('STARTED', j['id'], proc.pid, flush=True)
            counts = report(root)
            write(root/'launcher.json', {'status': 'preflight' if not gate <= finished else 'running', 'updated_at': stamp(),
                'launcher': identity(os.getpid()), 'live': [j for _, j in live], 'finished': len(finished),
                'failed': len(failed), 'queued': len(queued), 'status_counts': counts, 'elapsed_seconds': time.monotonic()-start})
            if not live and not queued:
                report(root, paired=True)
                if not promoted:
                    promotions(root); promoted = True; continue
                from impls.legacy.evaluation.baseline_verify import verify
                verify(root)
                if cfg.get('study_kind')=='planner_value_supervision':
                    from impls.legacy.utils.planner_value_supervision import verify_queries
                    verify_queries(root)
                # Beyond state indices, audit unchanged native minibatches across arms.
                groups = defaultdict(list)
                for j in jobs:
                    if j['kind']=='train' and j['id'] in finished:
                        s = read(root/'jobs'/j['id']/'summary.json')
                        groups[j['job']].append(s['native_batch_fingerprints'])
                if any(any(x != rows[0] for x in rows[1:]) for rows in groups.values()):
                    raise ValueError('Native batch fingerprints differ between arms')
                write(root/'analysis/batch_pairing.json', {'passed': True, 'groups': len(groups),
                    'scope': 'All state-index streams plus native full-batch fingerprints at steps1..4 and25k/50k.'})
                final = 'completed_with_failures' if failed else 'completed'
                status(root, final, failed=sorted(failed), elapsed_seconds=time.monotonic()-start)
                write(root/'launcher.json', {'status': final, 'updated_at': stamp(), 'live': [], 'finished': len(finished), 'failed': len(failed)})
                break
            time.sleep(10)
    except BaseException:
        for proc, _ in live:
            if proc.poll() is None: proc.terminate()
        for proc, j in live:
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            out = root/'jobs'/j['id']
            if (out/'status.json').exists() and read(out/'status.json')['status'] == 'running':
                status(out, 'interrupted', reason='Launcher stopped this worker after a campaign error',
                       worker_pid=proc.pid, worker_exit_code=proc.returncode)
        status(root, 'interrupted', error=traceback.format_exc())
        write(root/'launcher.json', {'status': 'interrupted', 'updated_at': stamp(), 'live': [], 'error': traceback.format_exc()})
        raise
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute', 'worker', 'status', 'report', 'verify'])
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--job')
    args = parser.parse_args(); root = args.root or PROJECT / read(args.config)['run_root']
    if args.action == 'prepare': print(prepare(args.config, args.root))
    elif args.action == 'execute': execute(root)
    elif args.action == 'worker': worker(root, args.job)
    elif args.action == 'report': print(report(root, paired=True))
    elif args.action == 'verify':
        from impls.legacy.evaluation.baseline_verify import verify
        print(verify(root))
    else: print(__import__('json').dumps(read(root/('launcher.json' if (root/'launcher.json').exists() else 'status.json')), ensure_ascii=False, indent=2))


if __name__ == '__main__': main()

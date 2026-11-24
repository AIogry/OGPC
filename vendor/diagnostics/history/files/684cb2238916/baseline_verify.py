"""Independent checks of inputs, paired traces, sampler matching and checkpoint integrity."""
from pathlib import Path
import collections
import numpy as np
from impls.utils.baseline_support import read,write,sha,stamp,dependencies


def verify(root):
    root=Path(root);dependencies(root)
    inv=read(root/'inventory.json');jobs=read(root/'jobs.json');models={r['id']:r for r in inv['selected']}
    for r in models.values():
        if sha(r['checkpoint'])!=r['checkpoint_sha256'] or sha(Path(r['artifacts'])/'flags.json')!=r['flags_sha256']:
            raise ValueError('Original input changed: '+r['id'])
    matched={};groups=collections.defaultdict(list);episodes=steps=boundary=cp_count=exact=0;failed=[]
    for j in jobs:
        out=root/'jobs'/j['id'];s=read(out/'status.json') if (out/'status.json').exists() else {'status':'queued'}
        if s['status']!='completed':
            failed.append({'job':j['id'],'state':s['status']});continue
        summary=read(out/'summary.json')
        if j['kind']=='train':
            groups[(j['job'],summary['updates'],summary['from_scratch'])].append((j['condition'],summary['common_state_indices_sha256']))
            protocol=read(out/'protocol.json')
            if protocol['visible_devices']!=read(root/'config.json')['gpu_uuid']:raise ValueError('Training GPU differs')
            for step in summary['checkpoints']:
                cp=out/f'checkpoint_{step}.pkl';meta=read(cp.with_suffix('.json'))
                if sha(cp)!=meta['sha256']:raise ValueError('Training checkpoint differs')
                cp_count+=1
        elif j['kind']=='planner':
            if sha(out/'planner.pkl')!=read(out/'planner.json')['sha256']:raise ValueError('Planner checkpoint differs')
            cp_count+=1
        elif j['kind']=='eval':
            rows=read(out/'records.json');protocol=read(out/'protocol.json')
            if protocol['backend']!='cpu' or not all('cpu' in d.lower() for d in protocol['policy_devices']):raise ValueError('Evaluation not CPU')
            with np.load(out/'trajectories.npz') as z:
                obs=z['observations'];act=z['actions'];oo=z['observation_offsets'];ao=z['action_offsets']
            if not np.isfinite(obs).all() or not np.isfinite(act).all() or np.any(np.abs(act)>1.+1e-6):raise ValueError('Invalid physical arrays')
            if len(oo)!=len(rows)+1 or len(ao)!=len(rows)+1:raise ValueError('Offset count differs')
            env=models[j['job']]['env'];point=env.startswith('point');tol=1. if point else .5
            # Frozen OGBench locomaze registrations: Point/Ant giant1000, Humanoid giant4000.
            registered_budget={'pointmaze-giant-navigate-v0':1000,'antmaze-giant-navigate-v0':1000,'humanoidmaze-giant-navigate-v0':4000}[env]
            budget=protocol.get('max_episode_steps',registered_budget)
            if budget!=registered_budget or protocol.get('goal_tolerance',tol)!=tol:raise ValueError('Environment budget/tolerance drift')
            for i,r in enumerate(rows):
                trace=obs[oo[i]:oo[i+1]];n=int(ao[i+1]-ao[i])
                if n!=r['steps'] or len(trace)!=n+1 or n>budget:raise ValueError('Trajectory length mismatch')
                if not np.array_equal(trace[0],np.asarray(r['initial_state'],np.float32)):raise ValueError('Initial state differs')
                dist=np.linalg.norm(trace[:,:2]-np.asarray(r['goal'])[:2],axis=1)
                if r['success'] and dist[-1]>tol+1e-5:raise ValueError('False recorded success')
                if not r['success'] and dist[-1]<tol-1e-5:raise ValueError('Missed recorded success')
                if np.any(dist[1:-1]<tol-1e-5):raise ValueError('Continued after reaching goal')
                key=(j['job'],j['evaluation_split'],r['task'],r['episode'])
                identity=[r[k] for k in ('initial_state','goal','env_seed','actor_seed')]
                if key in matched and identity!=matched[key]:raise ValueError('Paired task differs')
                matched[key]=identity
                episodes+=1;steps+=n;boundary+=abs(dist[-1]-tol)<=1e-5
            if summary['successes']!=sum(r['success'] for r in rows):raise ValueError('Summary differs')
            if 'episode_reproduction' in summary:
                if not summary['episode_reproduction']['all_success_and_lengths_exact']:raise ValueError('Native mismatch')
                exact+=summary['episode_reproduction']['checked']
    for key,arms in groups.items():
        if len({digest for _,digest in arms})!=1:raise ValueError(f'Paired training states differ: {key}')
    result={'verified_at':stamp(),'passed':True,'scope':'Completed records only; missing/failed jobs listed separately, not counted as zero success.',
        'original_checkpoints_unchanged':len(models),'physical_episodes_verified':episodes,'environment_steps_verified':steps,
        'float32_goal_boundary_cases':int(boundary),'experimental_checkpoints_verified':cp_count,
        'matched_training_groups':len(groups),'original_cpu_episode_reproductions':exact,'noncompleted_jobs':failed}
    write(root/'analysis/verification.json',result)
    return result

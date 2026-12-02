"""Single-head AWR/BC controls using the original agent and matched trainer."""
import copy
import os
from pathlib import Path
import shutil
import numpy as np
from impls.legacy.agents.baseline_actor_value import make_update, mutable_modules, module_differences
from impls.runtime.artifacts import read, write, status, policy_for, sha, stamp
from impls.legacy.utils.baseline_actor_value_training import datasets, preflight_batch, _frozen_slot_error

ARMS = ('high_actor_only','high_actor_unit','low_actor_only','low_actor_unit')


def configure(original, arm):
    if original['agent_name'] != 'hiql' or arm not in ARMS:
        raise ValueError('Registered isolation scope is HIQL')
    c=copy.deepcopy(original)
    if arm.endswith('_unit'):
        c['high_alpha' if arm.startswith('high') else 'low_alpha']=0.
    return c


def phase(arm, step, steps):
    if arm not in ARMS: raise ValueError(arm)
    return 'high_actor_only' if arm.startswith('high') else 'low_actor_only'


def train(root, job, arm, output, steps):
    from impls.legacy.utils.baseline_actor_value_training import train as matched_train
    return matched_train(root,job,arm,output,steps,allowed_arms=ARMS,configure=configure,select_phase=phase)


def preflight(root, job, output, platform='gpu'):
    from flax.core import FrozenDict
    p=policy_for(root,job,platform=platform)
    if p.method!='hiql' or p.record['env']!='pointmaze-giant-navigate-v0': raise ValueError('Wrong isolation model')
    ds,_=datasets(p);_,batch=preflight_batch(ds,p.config);original=p.agent;checks=[]
    for arm in ARMS:
        c=configure(p.config,arm);agent=original.replace(config=FrozenDict(c))
        chosen=phase(arm,1,50000);allowed=mutable_modules(agent.network.params,chosen)
        after,info=make_update('hiql',chosen)(agent,batch)
        native,_=agent.update(batch)
        changes=module_differences(p.jax,agent.network.params,after.network.params)
        parity=module_differences(p.jax,native.network.params,after.network.params)
        if any(changes[k]!=0. for k in changes if k not in allowed): raise AssertionError('Frozen module moved')
        if any(parity[k]!=0. for k in allowed): raise AssertionError('Selected head differs from native update')
        error=_frozen_slot_error(p.jax,agent.network.opt_state,after.network.opt_state,allowed)
        if error!=0.: raise AssertionError('Frozen optimizer slot moved')
        if not all(np.isfinite(float(v)) for v in info.values()): raise FloatingPointError('Nonfinite preflight')
        # Alpha=0 must coincide with unweighted log likelihood on that head.
        if arm.endswith('_unit'):
            function=agent.high_actor_loss if arm.startswith('high') else agent.low_actor_loss
            loss,details=function(batch,agent.network.params)
            if not np.allclose(float(loss),-float(details['bc_log_prob']),rtol=1e-6,atol=1e-6):
                raise AssertionError('Unit arm is not pure BC on selected head')
        checks.append({'arm':arm,'selected_modules':sorted(allowed),'module_max_change':changes,
            'selected_head_error':{k:parity[k] for k in allowed},'frozen_moment_error':error})
    write(Path(output)/'summary.json',{'job':job,'passed':True,'batch_size':p.config['batch_size'],'platform':platform,
        'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'checks':checks})
    p.env.close();status(output,'completed',stage='isolation_preflight',checks=len(checks))


def reuse_controls(root, source):
    """Import only complete, identically specified controls after main finishes."""
    root,source=Path(root),Path(source)
    marker=root/'control_reuse.json'
    if marker.exists():
        old=read(marker)
        if old['source_root']!=str(source): raise ValueError('Reuse source changed after import')
        return old
    ours,theirs=read(root/'config.json'),read(source/'config.json')
    for key in ('sampling_seed','fine_tune_steps','training_milestones','confirmation_episode_start',
                'confirmation_episodes_per_task','rollout_batch_size','gpu_uuid'):
        if ours[key]!=theirs[key]: raise ValueError('Incompatible control configuration: '+key)
    records={r['id']:r for r in read(source/'inventory.json')['selected']}
    for r in read(root/'inventory.json')['selected']:
        if r['checkpoint_sha256']!=records[r['id']]['checkpoint_sha256']:
            raise ValueError('Control ancestor differs')
    source_jobs={j['id']:j for j in read(source/'jobs.json')};copied=[]
    for job in read(root/'jobs.json'):
        if job['condition'] not in ('native','high_actor_only') or job['kind']=='preflight': continue
        if job['id'] not in source_jobs or source_jobs[job['id']]!=job: continue
        src=source/'jobs'/job['id'];dst=root/'jobs'/job['id']
        if not(src/'status.json').exists() or read(src/'status.json')['status']!='completed': continue
        if dst.exists(): raise FileExistsError(dst)
        files={p.relative_to(src).as_posix():sha(p) for p in src.rglob('*') if p.is_file()}
        shutil.copytree(src,dst)
        if any(sha(dst/rel)!=h for rel,h in files.items()): raise ValueError('Control copy checksum mismatch')
        copied.append({'job':job['id'],'kind':job['kind'],'source':str(src),'files_sha256':files})
    result={'imported_at':stamp(),'source_root':str(source),'jobs':copied,
        'scope':'Complete exact-spec original or high-actor weighted controls only. Other head/weight conditions are newly trained from the same1M ancestors.'}
    write(marker,result);return result

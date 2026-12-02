"""Official paired Ant rollouts for direct, waypoint-conditioned and native clones."""
from pathlib import Path

import numpy as np

from impls.legacy.evaluation.distillation_frames import batch_actions, checkpoint_digest, key_rows
from impls.legacy.evaluation.point_ant import evaluate
from impls.runtime.artifacts import read, sha, write
from impls.legacy.utils.point_ant_routes import RouteGraph
from impls.legacy.utils.point_ant_students import load_student, load_teacher, student_checkpoint


def weights(root, cfg, seed, arm):
    source = Path(cfg['student_root']) if arm=='D' else root
    variant = None if arm=='D' else arm
    cp = student_checkpoint(source,'ant','coghp',seed,300000,condition=variant)
    digest = (checkpoint_digest(root,cp) if arm=='D' else
              read(cp.parent/'summary.json')['checkpoint_sha256'])
    if digest!=read(cp.with_suffix('.json'))['sha256']:
        raise ValueError(f'Unexpected {arm} weight at {cp}')
    return cp,digest,variant


def evaluate_arm(root,seed,arm):
    cfg = read(root/'config.json')
    if arm in ('F','N'):
        condition = 'EXACT_G4' if arm=='F' else 'NATIVE'
        result = evaluate(root,'ant','coghp',seed,condition,arm=arm,graph_root=Path(cfg['parent_root']),
                          frame_stride=cfg['frame_stride'])
        record, = [r for r in read(root/'inventory.json')['selected'] if r['seed']==seed]
        expected = (1000000,record['checkpoint_sha256'])
    else:
        cp,digest,variant = weights(root,cfg,seed,arm)
        result = evaluate(root,'ant','coghp',seed,'ACTION_G4',arm=arm,
                          graph_root=Path(cfg['parent_root']),checkpoint=cp,step=300000,
                          expected_sha256=digest,student_condition=variant,frame_stride=cfg['frame_stride'])
        expected = (300000,digest)
    if (result['loaded_checkpoint_step'],result['loaded_checkpoint_sha256']) != expected:
        raise ValueError(f'Evaluation used wrong {arm} checkpoint')
    return result


def measure_new_frames(root,seed):
    cfg = read(root/'config.json')
    graph = RouteGraph(Path(cfg['parent_root']),'ant')
    size = cfg['rollout_batch_size']
    policy = load_teacher(root,'ant','coghp',seed)
    models = {}
    for arm in ('D','L','B'):
        cp,digest,variant = weights(root,cfg,seed,arm)
        models[arm] = load_student(root,'ant','coghp',seed,step=300000,checkpoint=cp,
                                   expected_sha256=digest,condition=variant)
    summary = {}
    folder = root/'analysis/B'/f's{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    try:
        for arm in cfg['conditions']:
            result = read(root/'evaluations/ant/coghp'/f's{seed}'/arm/'result.json')
            records_path = root/result['records']
            frame_path = records_path.parent/'frames.npz'
            if sha(frame_path)!=result['frame_sha256']:
                raise ValueError('Changed native-precision frames')
            rows = read(records_path)
            with np.load(frame_path) as z:
                s, offsets, stride = z['states'],z['offsets'],int(z['stride'])
            g = np.repeat([r['goal'] for r in rows],np.diff(offsets),axis=0)
            u,diag = graph.commands(s,g)
            keys = key_rows(policy,322053+seed,len(s))
            actions = {a:batch_actions(actor,s,targets,keys,size) for a,actor,targets in (
                ('F',policy.actions,u),('N',policy.actions,g),('L',models['L'].actions,u),
                ('D',models['D'].actions,g),('B',models['B'].actions,g))}
            with np.load(result['trajectory']) as z:
                stored = np.concatenate([z['actions'][a:b:stride] for a,b in zip(z['action_offsets'][:-1],z['action_offsets'][1:])])
            parity = float(np.max(np.abs(actions[arm]-stored)))
            if parity>1e-5:
                raise ValueError(f'Native-precision same-frame actions differ from {arm} rollout by {parity}')
            np.savez_compressed(folder/f'{arm}.npz',offsets=offsets,
                                frame_step=np.concatenate([np.arange(0,r['steps'],stride) for r in rows]),
                                tasks=np.array([r['task'] for r in rows]),episodes=np.array([r['episode'] for r in rows]),
                                **actions,fallback=diag['fallback'])
            summary[arm] = dict(frames=len(s),sha256=sha(folder/f'{arm}.npz'),own_actions_max_abs=parity)
        write(folder/'frames.json',summary)
    finally:
        policy.env.close()

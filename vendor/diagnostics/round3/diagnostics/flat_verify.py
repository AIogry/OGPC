"""Read-back integrity, original-evaluation and physical trace verification."""
import argparse
import csv
from pathlib import Path
from impls.utils.ogpc_sources import local_teacher_source
from impls.utils.baseline_support import source_witness
import numpy as np
from .common import read,write,sha256,stamp


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    root=p.parse_args().campaign.resolve();inv=read(root/'inventory.json')
    if read(root/'flat_study_status.json')['status']!='completed':raise ValueError('Study still running.')
    if (root/'retrieval_study_status.json').exists() and read(root/'retrieval_study_status.json')['status']!='completed':
        raise ValueError('Retrieval follow-up still running.')
    files=set();checked_sources=0
    for source,meta in inv['source_verification'].items():
        source=Path(source);manifest=read(source.parent/'campaign.json')
        if sha256(source.parent/'campaign.json')!=meta['manifest_sha256']:raise ValueError('Input campaign changed.')
        source = local_teacher_source(source, meta['source_signature'])
        for path,digest in manifest['source']['files'].items():
            if sha256(source/path)!=digest:raise ValueError('Frozen baseline source changed.')
            checked_sources+=1
    for model in inv['selected']:
        if sha256(model['checkpoint'])!=model['checkpoint_sha256']:raise ValueError('Checkpoint changed.')
        if sha256(Path(model['artifacts'])/'flags.json')!=model['flags_sha256']:raise ValueError('Flags changed.')
    history = read(root/'history.json')
    teacher = local_teacher_source(Path(history['baseline_root']) / 'source')
    metrics = {Path(entry['path']): relative for relative, entry
               in history['frozen_metric_definition_sources'].items()}
    def check_history(value):
        if isinstance(value,dict):
            if 'path' in value and 'sha256' in value:
                path=Path(value['path'])
                if path not in files:
                    if path in metrics:
                        source_witness(teacher, metrics[path], value['sha256'])
                    elif path.suffix == '.py':
                        source_witness(path.parent, path.name, value['sha256'])
                    elif sha256(path)!=value['sha256']:raise ValueError('Historical input changed: '+str(path))
                    files.add(path)
            for child in value.values():check_history(child)
        elif isinstance(value,list):
            for child in value:check_history(child)
    check_history(history)
    snapshots={}
    for path in root.glob('*source_manifest.json'):
        folder=root/path.name.removesuffix('_manifest.json');manifest=read(path)
        for name,digest in manifest.items():
            source_witness(folder, name, digest)
        snapshots[folder.name]=len(manifest)
    probes=list((root/'flat_probe').glob('*/summary.json'))
    if len(probes)!=27:raise ValueError('Incomplete probe matrix.')
    query_count=0
    for path in probes:
        summary=read(path);identity=read(path.parent/'identity.json')
        data_path=Path(read(Path(identity['checkpoint']['artifacts'])/'flags.json')['dataset_dir'])/(summary['env']+'-val.npz')
        if sha256(data_path)!=summary['validation_sha256']:raise ValueError('Probe data changed.')
        if read(path.parent/'status.json')['status']!='completed':raise ValueError('Probe failed.')
        if not summary['self_checks']['network_outputs_and_gradients_finite']:raise ValueError('Invalid probe output.')
        with np.load(path.parent/'arrays.npz') as arrays:
            if len(arrays['start_index'])!=2560:raise ValueError('Unexpected probe coverage.')
            for name in arrays.files:
                if name.endswith('_heads') or name in ('actor_mean','actor_native','q_action_gradient'):
                    if not np.isfinite(arrays[name]).all():raise ValueError('Nonfinite model output.')
            query_count+=len(arrays['start_index'])
    native={};original_episodes=0
    for model in inv['selected']:
        if not model['env'].startswith('pointmaze'):continue
        folder=root/'native_cpu'/model['id'];rows=read(folder/'records.json')
        with (Path(model['artifacts'])/'eval_episodes.csv').open() as f:
            original={(int(x['task_id']),int(x['episode'])):x for x in csv.DictReader(f) if int(x['step'])==1000000}
        if len(rows)!=250:raise ValueError('Native count mismatch.')
        for row in rows:
            old=original[(row['task'],row['episode'])]
            if row['steps']!=int(old['length']) or row['success']!=bool(float(old['success'])) or row['env_seed']!=int(old['environment_seed']):
                raise ValueError('Original native episode did not reproduce.')
            original_episodes+=1
        native[model['id']]={(x['task'],x['episode']):x for x in rows}
    phases={};trials=steps=boundary=0
    for scheduler in sorted(root.glob('*_cpu_scheduler.json')):
        schedule=read(scheduler);phase=scheduler.name.removesuffix('_scheduler.json')
        if schedule['status']!='completed' or schedule['live'] or schedule['queued']:raise ValueError('Nonterminal phase.')
        phase_count=0
        for job in schedule['completed']:
            folder=root/phase/job['id'];rows=read(folder/'records.json');summary=read(folder/'summary.json')
            if read(folder/'status.json')['status']!='completed':raise ValueError('Nonterminal worker.')
            with np.load(folder/'trajectories.npz') as z:
                obs=z['observations'];actions=z['actions'];oo=z['observation_offsets'];ao=z['action_offsets']
            if not np.isfinite(obs).all() or not np.isfinite(actions).all() or np.any(np.abs(actions)>1):raise ValueError('Invalid physical arrays.')
            if len(oo)!=len(rows)+1 or len(ao)!=len(oo):raise ValueError('Trace offsets differ.')
            for i,row in enumerate(rows):
                ref=native[job['id']][(row['task'],row['episode'])]
                for key in ('initial_state','goal','env_seed','actor_seed'):
                    if row[key]!=ref[key]:raise ValueError('Paired starting conditions differ.')
                trace=obs[oo[i]:oo[i+1]];count=int(ao[i+1]-ao[i])
                if count!=row['steps'] or len(trace)!=count+1 or count>1000:raise ValueError('Trace/budget mismatch.')
                if not np.array_equal(trace[0],np.asarray(row['initial_state'],np.float32)):raise ValueError('Trace initial state differs.')
                # Frozen PointMaze maze.py:79 uses a 1m XY success ball; step():429 uses <=.
                dist=np.linalg.norm(trace[:,:2]-np.asarray(row['goal'])[:2],axis=1)
                if row['success'] and dist[-1]>1.+1e-5:raise ValueError('False success in trace.')
                if not row['success'] and dist[-1]<1.-1e-5:raise ValueError('Missed success in trace.')
                if np.any(dist[1:-1]<1.-1e-5):raise ValueError('Trace continued after first success.')
                boundary+=int(abs(dist[-1]-1.)<=1e-5);steps+=count;trials+=1;phase_count+=1
            if sum(x['success'] for x in rows)!=summary['successes']:raise ValueError('Summary count differs.')
        phases[phase]=phase_count
    expected={'native_cpu':2250,'pilot_noise_iid_cpu':450,'pilot_noise_hold10_cpu':450,
              'pilot_random_local_cpu':450,'pilot_q_local_cpu':300,'pilot_q_grid_cpu':300}
    for name,count in expected.items():
        if phases.get(name)!=count:raise ValueError('Missing planned phase '+name)
    for decision in read(root/'promotion_decisions.json')['decisions']:
        if decision['promoted']:
            if phases.get('confirm_'+decision['method']+'_'+decision['decoder']+'_cpu')!=600:
                raise ValueError('Promoted decoder lacks confirmation.')
    if (root/'retrieval_promotion.json').exists():
        for kind in ('adv','random','mean'):
            if phases.get('pilot_retrieval_'+kind+'_cpu')!=150:raise ValueError('Incomplete retrieval controls.')
        if read(root/'retrieval_promotion.json')['promoted'] and phases.get('confirm_gcivl_retrieval_adv_cpu')!=600:
            raise ValueError('Retrieval confirmation missing.')
        for path in root.glob('*retrieval*cpu/*/summary.json'):
            entry=read(path)['retrieval']
            if sha256(entry['training_data_path'])!=entry['training_data_sha256']:raise ValueError('Retrieval training data changed.')
    postchecks=list((root/'analysis/decoder_audits').glob('*/summary.json'))
    if len(postchecks)!=6:raise ValueError('Missing decoder verification matrix.')
    for path in postchecks:
        result=read(path)
        if result['saved_action_check']['mismatch_count']!=0 or not result['source_files_unchanged']:
            raise ValueError('Saved decoding actions could not be independently reproduced.')
    gpu=read(root/'flat_probe_scheduler.json');peaks={}
    for index in (0,1):
        events=[]
        for job in gpu['completed']:
            if job['slot'][0]==index:events.extend([(job['started_at'],1),(job['finished_at'],-1)])
        live=peak=0
        for _,change in sorted(events):live+=change;peak=max(peak,live)
        if peak>2:raise ValueError('GPU inference concurrency exceeded two.')
        peaks[str(index)]=peak
    write(root/'analysis/verification.json',{'verified_at':stamp(),'passed':True,
      'unchanged_checkpoints':len(inv['selected']),'unchanged_original_flags':len(inv['selected']),
      'frozen_baseline_source_files_verified':checked_sources,'history_source_files_verified':len(files),
      'diagnostic_snapshots':snapshots,'static_probe_queries':query_count,
      'original_cpu_episodes_exactly_reproduced':original_episodes,'physical_trajectories_verified':trials,
      'environment_steps_verified':steps,'float32_goal_boundary_cases':boundary,'phase_episode_counts':phases,
      'decoder_actions_independently_recomputed':6*256,
      'gpu_peak_workers':peaks,'training_updates':0,
      'scope':'Checks input identities, paired physical traces, original CSV outcomes and experiment coverage; does not prove hypothesized mechanisms or new algorithm superiority.'})
    print('VERIFIED',trials,'rollouts;',query_count,'static queries;',original_episodes,'original episodes')


if __name__=='__main__':main()

"""Independently check input integrity, paired coverage and recorded trajectories."""
import argparse
import csv
from pathlib import Path
from impls.utils.ogpc_sources import local_teacher_source
from impls.utils.baseline_support import source_witness
import numpy as np
from .common import read,write,sha256,stamp
from .analysis import PHASES


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);args=p.parse_args();root=args.campaign.resolve()
    inventory=read(root/'inventory.json');input_files=0;dataset_files={};native_csv_rows=0
    for source,identity in inventory['source_verification'].items():
        source=Path(source);manifest=read(source.parent/'campaign.json')
        if sha256(source.parent/'campaign.json')!=identity['manifest_sha256']:raise ValueError('Input campaign manifest changed.')
        source = local_teacher_source(source, identity['source_signature'])
        for name,digest in manifest['source']['files'].items():
            if sha256(source/name)!=digest:raise ValueError(f'Input source changed: {name}')
            input_files+=1
        for name,entry in identity['datasets'].items():
            if 'giant' in name and '-val.npz' in name:
                dataset_files[entry['path']]=entry['sha256']
    for path,digest in dataset_files.items():
        if sha256(path)!=digest:raise ValueError(f'Validation dataset changed: {path}')
    for record in inventory['selected']:
        if sha256(record['checkpoint'])!=record['checkpoint_sha256']:raise ValueError('Input checkpoint changed.')
        if sha256(Path(record['artifacts'])/'flags.json')!=record['flags_sha256']:raise ValueError('Original configuration changed.')
        with (Path(record['artifacts'])/'eval_episodes.csv').open() as stream:
            original={(int(x['task_id']),int(x['episode'])):x for x in csv.DictReader(stream)
                      if int(x['step'])==1000000}
        rows=read(root/'native_cpu'/record['id']/'records.json')
        if len(rows)!=250 or len(original)!=len(rows):raise ValueError('Original episode coverage differs.')
        for row in rows:
            old=original[(row['task'],row['episode'])]
            if (row['env_seed']!=int(old['environment_seed']) or row['steps']!=int(old['length'])
                    or row['success']!=bool(float(old['success']))):
                raise ValueError('Native trace differs from original evaluation CSV.')
            native_csv_rows+=1
    source_snapshots={}
    for manifest in root.glob('*source_manifest.json'):
        folder=root/manifest.name.removesuffix('_manifest.json')
        files=read(manifest)
        for name,digest in files.items():
            source_witness(folder, name, digest)
        source_snapshots[folder.name]=len(files)
    coverage={}
    for phase,n in PHASES.items():
        files=list((root/phase).glob('*/summary.json'))
        if len(files)!=n:raise ValueError(f'Incomplete phase {phase}')
        for file in files:
            if read(file.parent/'status.json')['status']!='completed':raise ValueError('Nonterminal worker.')
        coverage[phase]=len(files)
    geometry=read(root/'analysis/environment_geometry.json');trials=steps=ambiguous=0
    for phase in ('native_cpu','goal_alias_cpu','oracle_route_cpu','action_gain2_cpu','oracle_near_cpu','oracle_matched_scale_cpu'):
        for folder in sorted((root/phase).iterdir()):
            if not (folder/'summary.json').exists():continue
            summary=read(folder/'summary.json');records=read(folder/'records.json')
            env=summary['job'].split('__')[1];tol=geometry[env]['goal_tolerance'];budget=geometry[env]['max_episode_steps']
            with np.load(folder/'trajectories.npz') as z:
                obs=z['observations'];actions=z['actions'];oo=z['observation_offsets'];ao=z['action_offsets']
            if not np.isfinite(obs).all() or not np.isfinite(actions).all() or np.any(np.abs(actions)>1):
                raise ValueError('Invalid recorded states/actions.')
            if len(oo)!=len(records)+1 or len(ao)!=len(oo):raise ValueError('Trace offset count mismatch.')
            for i,row in enumerate(records):
                state=obs[oo[i]:oo[i+1]];count=int(ao[i+1]-ao[i])
                if count!=row['steps'] or len(state)!=count+1 or count>budget:raise ValueError('Trace length mismatch.')
                if not np.array_equal(state[0],np.asarray(row['initial_state'],np.float32)):raise ValueError('Initial trace mismatch.')
                dist=np.linalg.norm(state[:,:2]-np.asarray(row['goal'])[:2],axis=1)
                # Traces store float32; allow only a narrow rounding band at the boundary.
                if row['success'] and dist[-1]>tol+1e-5:raise ValueError('Recorded success lacks XY hit.')
                if not row['success'] and dist[-1]<tol-1e-5:raise ValueError('Unreported success.')
                if np.any(dist[1:-1]<tol-1e-5):raise ValueError('Rollout continued after an unambiguous goal hit.')
                ambiguous+=int(abs(dist[-1]-tol)<=1e-5);steps+=count;trials+=1
            if summary['successes']!=sum(row['success'] for row in records):raise ValueError('Aggregate success mismatch.')
            print(phase,folder.name,'verified',flush=True)
    counter_controls=0;witnesses=0
    for phase in ('point_counterfactual_cpu','point_counterfactual_long_cpu'):
        for file in (root/phase).glob('*/interventions/records.json'):
            for row in read(file):
                if row['condition']=='native':
                    if not row['matches_recorded_outcome']:raise ValueError('Counterfactual factual control failed.')
                    counter_controls+=1
    for file in (root/'local_witness_cpu').glob('*/cases.json'):
        for case in read(file):
            if not 1<=case['witness_first_hit']<=case['horizon']:raise ValueError('Invalid physical reachability witness.')
            witnesses+=1
    gpu_peaks={}
    for phase in ('screen','point_field','goal_alias_scores'):
        schedule=read(root/(phase+'_scheduler.json'));events={0:[],1:[]}
        for job in schedule['completed']:
            gpu=job['slot'][0];events[gpu]+=[(job['started_at'],1),(job['finished_at'],-1)]
        peaks={}
        for gpu,ev in events.items():
            live=peak=0
            for _,delta in sorted(ev):live+=delta;peak=max(peak,live)
            if peak>2:raise ValueError('GPU concurrency exceeded two.')
            peaks[str(gpu)]=peak
        gpu_peaks[phase]=peaks
    result={'verified_at':stamp(),'input_checkpoints_unchanged':len(inventory['selected']),
        'original_flags_unchanged':len(inventory['selected']),'frozen_input_source_files_verified':input_files,
        'validation_datasets_verified':len(dataset_files),'native_episodes_checked_directly_against_original_csv':native_csv_rows,
        'diagnostic_source_snapshots':source_snapshots,'phase_coverage':coverage,
        'benchmark_format_trajectories_verified':trials,'environment_steps_verified':steps,
        'float32_goal_boundary_cases':ambiguous,'counterfactual_native_controls_verified':counter_controls,
        'local_witness_records_verified':witnesses,'gpu_max_concurrency':gpu_peaks,
        'passed':True,'scope':'Actual arrays/records, checkpoint hashes and frozen source identities; this validates recorded experiments, not a proof of general method superiority.'}
    write(root/'analysis/verification.json',result);print(result,flush=True)


if __name__=='__main__':main()

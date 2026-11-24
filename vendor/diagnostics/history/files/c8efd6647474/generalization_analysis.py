"""Spatial failure overlap and data coverage, plus reports for new interventions."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import csv
import numpy as np
from scipy.spatial import cKDTree
from .common import read,write,sha256,stamp
from .generalization_study import native_records


def mine(root):
    config=read(root/'config.json');out=root/'analysis';out.mkdir(exist_ok=True)
    if (out/'prior_failures.json').exists():raise FileExistsError('Preserve existing spatial analysis.')
    groups=defaultdict(dict);identities={};missing=[]
    for old in map(Path,config['native_sources']):
        for record in read(old/'inventory.json')['selected']:
            path=old/'native_cpu'/record['id']/'records.json'
            if not path.exists():
                missing.append(str(path));continue
            rows=read(path);identities[str(path)]=sha256(path)
            groups[record['env']].setdefault(record['method'],[]).extend([{**x,'model_seed':record['seed']} for x in rows])
    results={}
    for env,methods in groups.items():
        names=sorted(methods);by={m:{(x['model_seed'],x['task'],x['episode']):x for x in methods[m]} for m in names}
        keys=sorted(by[names[0]])
        for m in names:
            if sorted(by[m])!=keys:raise ValueError('Unequal prior experiment coverage.')
            for key in keys:
                a,b=by[m][key],by[names[0]][key]
                for field in ('env_seed','goal','initial_state'):
                    if a[field]!=b[field]:raise ValueError('Unpaired prior model initial conditions.')
        success=np.array([[by[m][k]['success'] for k in keys] for m in names],bool)
        disagreement=np.mean(success[:,None,:]!=success[None,:,:],axis=-1)
        rescue=np.array([[np.sum(~success[i]&success[j]) for j in range(len(names))] for i in range(len(names))])
        hotspot={}
        for m in names:
            exposure=Counter();end=Counter();start=Counter();stationary=Counter()
            for row in methods[m]:
                cells=[tuple(c) for c in row['cell_sequence']]
                exposure.update(set(cells));start[cells[0]]+=1
                if not row['success']:
                    end[cells[-1]]+=1
                    if row['tail_100_displacement']<.2:stationary[cells[-1]]+=1
            cells=[{'cell':cell,'episode_exposure':exposure[cell],'failed_endpoints':end[cell],
                    'failed_endpoints_per_exposed_episode':end[cell]/exposure[cell],
                    'starts':start[cell],'stationary_failed_endpoints':stationary[cell]}
                   for cell in exposure if exposure[cell]>=10]
            cells.sort(key=lambda x:x['failed_endpoints'],reverse=True)
            hotspot[m]={'cells':cells,'top3_failure_endpoint_share':sum(x['failed_endpoints'] for x in cells[:3])/max(1,sum(end.values())),
               'failed_episodes':sum(end.values()),'note':'Endpoint counts conditioned on episode exposure, not a causal hazard estimate. Starts/tasks/route choices confound spatial concentration.'}
        results[env]={'methods':names,'paired_episodes':len(keys),'success_by_method':dict(zip(names,np.mean(success,axis=1))),
          'hindsight_any_fixed_method_success':float(np.mean(success.any(0))),
          'best_single_mean_success':float(np.mean(success,axis=1).max()),
          'all_methods_failed_count':int(np.sum(~success.any(0))),
          'all_methods_failed_cases':[keys[i] for i in np.flatnonzero(~success.any(0))],
          'outcome_disagreement':disagreement,'rescue_counts_row_failed_column_succeeded':rescue,
          'hotspots':hotspot,
          'scope':'Same environment/task/episode/model-seed starting conditions. Hindsight one-model-per-episode selection uses outcomes and cannot be deployed; it is not an upper bound on within-episode switching.'}
    write(out/'prior_failures.json',{'created_at':stamp(),'source_record_sha256':identities,
      'inventoried_models_without_saved_native_trajectories':missing,'environments':results})
    point='pointmaze-giant-navigate-v0';meta=read(root/'data_graph/metadata.json')
    with np.load(meta['training_file'],allow_pickle=False) as z:
        states=np.asarray(z['observations'],np.float32);term=np.asarray(z['terminals'],bool)
    tree=cKDTree(states);ends=np.flatnonzero(term);episode=np.searchsorted(ends,np.arange(len(states)))
    reference=groups[point]['qrl'];coverage=[]
    def witness(a,b):
        si=np.asarray(sorted(tree.query_ball_point(np.asarray(a)[:2],1.)),int)
        gi=np.asarray(sorted(tree.query_ball_point(np.asarray(b)[:2],1.)),int)
        if not len(si) or not len(gi):return {'start_neighbors':len(si),'goal_neighbors':len(gi),'has_ordered_single_trajectory':False,'shortest_recorded_gap':None}
        ix=np.searchsorted(gi,si,side='right');valid=ix<len(gi);ss=si[valid];gg=gi[ix[valid]]
        valid=episode[ss]==episode[gg];gaps=gg[valid]-ss[valid]
        return {'start_neighbors':len(si),'goal_neighbors':len(gi),
           'has_ordered_single_trajectory':bool(len(gaps)),
           'shortest_recorded_gap':int(gaps.min()) if len(gaps) else None,
           'within_1000_recorded_steps':bool(len(gaps) and gaps.min()<=1000)}
    for row in reference:
        coverage.append({'model_seed':row['model_seed'],'task':row['task'],'episode':row['episode'],
          'env_seed':row['env_seed'],'start':row['initial_state'],'goal':row['goal'],
          'forward':witness(row['initial_state'],row['goal']),
          'reverse':witness(row['goal'],row['initial_state'])})
    write(out/'training_trajectory_coverage.json',{'created_at':stamp(),'training_sha256':meta['training_sha256'],
      'radius_m':1.,'cases':coverage,
      'scope':'Checks actual raw training observations within1m of each endpoint, in temporal order within one recorded trajectory. This is a coverage diagnostic, not exact-start executability; absence of an ordered segment is not absence of all possible interpolated solutions. No validation data enters the graph.'})
    print('MINED',sum(x['paired_episodes']*len(x['methods']) for x in results.values()),'prior episodes;',len(coverage),'endpoint pairs')


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--mode',choices=('mine',),required=True)
    args=p.parse_args();mine(args.campaign.resolve())


if __name__=='__main__':main()

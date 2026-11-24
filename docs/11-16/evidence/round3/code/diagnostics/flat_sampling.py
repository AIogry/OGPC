"""Compare actual actor/future-value temporal sampling on raw training boundaries."""
import argparse
from pathlib import Path
import numpy as np
from .common import read,write,sha256,stamp


def stats(x):
    return {'mean':float(np.mean(x)),'median':float(np.median(x)),
      'p90':float(np.quantile(x,.9)),'fraction_over_100':float(np.mean(x>100)),
      'fraction_over_500':float(np.mean(x>500)),'fraction_over_1000':float(np.mean(x>1000))}


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    root=p.parse_args().campaign.resolve();out=root/'analysis/goal_sampling.json'
    if out.exists():raise FileExistsError(out)
    models=read(root/'inventory.json')['selected'];result={}
    for env in sorted({x['env'] for x in models}):
        rows=[x for x in models if x['env']==env]
        flags=[read(Path(x['artifacts'])/'flags.json') for x in rows]
        for f in flags:
            c=f['agent']
            if c['actor_geom_sample'] or c['actor_p_trajgoal']!=1 or not c['value_geom_sample'] or c['discount']!=.995:
                raise ValueError('Temporal sampling assumptions differ from frozen configuration.')
        path=Path(flags[0]['dataset_dir'])/(env+'.npz')
        with np.load(path,allow_pickle=False) as z:terminal=np.asarray(z['terminals'],bool)
        ends=np.flatnonzero(terminal);valid=np.flatnonzero(~terminal)
        rng=np.random.default_rng(173330);indices=rng.choice(valid,250000,replace=True)
        remaining=ends[np.searchsorted(ends,indices)]-indices
        uniform=rng.random(len(indices));actor=np.round(uniform+remaining*(1-uniform)).astype(int)
        raw_geom=rng.geometric(.005,len(indices));future=np.minimum(raw_geom,remaining)
        result[env]={'training_file':str(path),'training_sha256':sha256(path),'queries':len(indices),
          'actor_uniform_future':stats(actor),'value_conditional_geometric_future':stats(future),
          'geometric_clipped_to_endpoint_fraction':float(np.mean(raw_geom>remaining)),
          'trajectory_length_in_observations':stats(np.diff(np.r_[-1,ends])),
          'mixing_by_method':{f['agent']['agent_name']:{k:f['agent'][k] for k in ('value_p_curgoal','value_p_trajgoal','value_p_randomgoal')} for f in flags}}
    write(out,{'created_at':stamp(),'seed':173330,'source_sha256':sha256(__file__),'environments':result,
      'scope':'Fresh deterministic Monte Carlo samples using the exact temporal formulas and actual raw training episode boundaries. Value distribution is conditional on its future-trajectory branch; current/random branches are separate. Temporal offset is not shortest-path distance or guaranteed current-policy reachability. No training or simulator transitions.'})
    print(result)


if __name__=='__main__':main()

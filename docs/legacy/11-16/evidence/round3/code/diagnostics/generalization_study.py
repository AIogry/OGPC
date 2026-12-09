"""Finite, registered experiment sequence and held-out episode confirmations."""
import argparse
from pathlib import Path
import subprocess
import sys
import numpy as np
from .common import read,write,stamp


def native_records(root,job):
    paths=[Path(p)/'native_cpu'/job/'records.json' for p in read(root/'config.json')['native_sources']]
    matches=[p for p in paths if p.exists()]
    if len(matches)!=1:raise ValueError('Ambiguous/missing original native record.')
    return {(x['task'],x['episode']):x for x in read(matches[0])}


def phase_rates(root,phase,method):
    rates=[]
    for file in sorted((root/phase).glob(method+'__*/summary.json')):
        d=read(file);rows=read(file.parent/'records.json');base=native_records(root,d['job'])
        original=[base[(x['task'],x['episode'])]['success'] for x in rows]
        rates.append({'job':d['job'],'success':d['success_rate'],'native':float(np.mean(original)),
                      'gain':d['success_rate']-float(np.mean(original))})
    return rates


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--campaign',type=Path,required=True)
    root=parser.parse_args().campaign.resolve();config=read(root/'config.json');state=root/'generalization_status.json'
    if state.exists():raise FileExistsError(state)
    def launch(name,kind=None,start=0,count=10,jobs=None):
        write(state,{'status':'running','phase':name,'updated_at':stamp()})
        command=[sys.executable,'-u','-m','diagnostics.runner','--campaign',str(root),
                 '--source-name','experiment_source','--cpu-workers','6','--tag',name,
                 '--phase','generalization_cpu' if kind else 'native_cpu','--episodes',str(count),'--episode-start',str(start)]
        if kind:command+=['--diagnostic',kind]
        if jobs:command+=['--jobs',*jobs]
        subprocess.run(command,check=True)
        if read(root/(name+'_scheduler.json'))['status']!='completed':raise RuntimeError('Worker failed in '+name)
    launch('native_cpu')
    for kind in ('reverse','graph_reference','reverse_reference','graph_policy','fixed1','fixed2','periodic','stalled'):
        launch(kind+'_cpu',kind)
    methods=sorted({x['method'] for x in read(root/'inventory.json')['selected']});decisions=[]
    for method in methods:
        rates=phase_rates(root,'graph_policy_cpu',method)
        if len(rates)!=3:raise ValueError('Incomplete graph condition.')
        promote=np.mean([x['gain'] for x in rates])>=.1-1e-12 and sum(x['gain']>0 for x in rates)>=2 and np.mean([x['success'] for x in rates])>=.5
        decisions.append({'method':method,'kind':'graph_policy','rates':rates,'promoted':bool(promote)})
        fixed0=rates[0]['native'];one=phase_rates(root,'fixed1_cpu',method)[0]['success'];two=phase_rates(root,'fixed2_cpu',method)[0]['success']
        stalled=phase_rates(root,'stalled_cpu',method)[0]['success'];periodic=phase_rates(root,'periodic_cpu',method)[0]['success']
        chosen='stalled' if stalled>=periodic else 'periodic';best=max(fixed0,one,two);score=max(stalled,periodic)
        decisions.append({'method':method,'kind':chosen,'fixed_scores':[fixed0,one,two],
             'pilot_success':score,'best_fixed_success':best,'promoted':bool(score-best>=.1-1e-12)})
    write(root/'promotion_decisions.json',{'decided_at':stamp(),'decisions':decisions,'scope':'Selection uses episodes0..9 only. Confirmations use10..49 without changing rules; same tasks and trained models.'})
    records=read(root/'inventory.json')['selected']
    for d in decisions:
        if not d['promoted']:continue
        jobs=[x['id'] for x in records if x['method']==d['method'] and (d['kind']=='graph_policy' or x['seed']==0)]
        launch('confirm_'+d['method']+'_'+d['kind']+'_cpu',d['kind'],10,40,jobs)
        if d['kind']!='graph_policy':
            for kind in ('fixed1','fixed2'):launch('confirm_'+d['method']+'_'+kind+'_cpu',kind,10,40,jobs)
    write(state,{'status':'completed','finished_at':stamp(),'promoted_conditions':sum(x['promoted'] for x in decisions)})


if __name__=='__main__':main()

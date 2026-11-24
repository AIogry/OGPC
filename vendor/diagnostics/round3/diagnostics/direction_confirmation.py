"""Adaptive confirmation of large task-reversal asymmetries on reserved episodes."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from .common import read,write,stamp
from .generalization_study import phase_rates


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    root=p.parse_args().campaign.resolve();state=root/'direction_confirmation_status.json'
    if state.exists():raise FileExistsError(state)
    write(root/'direction_confirmation_protocol.json',{'registered_at':stamp(),
       'scope':'Exploratory addition after seeing the reversal pilot; does not alter original conditions. Confirmation uses previously untested reversed episodes10..49, same tasks and trained seeds.',
       'selection':'Absolute three-seed mean reverse-minus-forward success >=20pp, with at least2 seeds changing in the mean direction.',
       'controls':'Same training-data-only reference follower in both directions on episodes10..49, all3 environment-seed groups. These references certify only cases they actually solve.'})
    write(state,{'status':'waiting_for_core','updated_at':stamp()});deadline=time.monotonic()+1800
    while read(root/'generalization_status.json')['status']!='completed':
        core=read(root/'generalization_status.json');scheduler=root/(core.get('phase','')+'_scheduler.json')
        if scheduler.exists() and read(scheduler)['status'] in ('failed','interrupted'):raise RuntimeError('Core experiment failed.')
        if time.monotonic()>deadline:raise TimeoutError('Core study did not finish.')
        time.sleep(10)
    decisions=[];models=read(root/'inventory.json')['selected']
    for method in sorted({x['method'] for x in models}):
        rows=phase_rates(root,'reverse_cpu',method);delta=np.mean([x['gain'] for x in rows])
        promote=abs(delta)>=.2-1e-12 and sum(x['gain']*delta>0 for x in rows)>=2
        decisions.append({'method':method,'pilot_mean_reverse_minus_forward':delta,'pilot_seeds':rows,'promoted':bool(promote)})
    write(root/'direction_confirmation_decisions.json',{'decided_at':stamp(),'decisions':decisions})
    def launch(kind,name,jobs=None):
        write(state,{'status':'running','phase':name,'updated_at':stamp()})
        command=[sys.executable,'-u','-m','diagnostics.runner','--campaign',str(root),
          '--source-name','experiment_source','--phase','generalization_cpu','--cpu-workers','6',
          '--diagnostic',kind,'--tag',name,'--episodes','40','--episode-start','10']
        if jobs:command+=['--jobs',*jobs]
        subprocess.run(command,check=True)
        if read(root/(name+'_scheduler.json'))['status']!='completed':raise RuntimeError('Direction worker failed.')
    if any(x['promoted'] for x in decisions):
        for kind in ('graph_reference','reverse_reference'):launch(kind,'direction_confirm_'+kind+'_cpu')
        for d in decisions:
            if d['promoted']:
                launch('reverse','direction_confirm_'+d['method']+'_cpu',[x['id'] for x in models if x['method']==d['method']])
    write(state,{'status':'completed','finished_at':stamp(),'promoted_methods':[x['method'] for x in decisions if x['promoted']]})


if __name__=='__main__':main()

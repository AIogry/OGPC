"""Check fast switching and action averaging for pilot-selected policy portfolios."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
from .common import read,write,stamp


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    root=p.parse_args().campaign.resolve();state=root/'portfolio_controls_status.json'
    if state.exists():raise FileExistsError(state)
    write(root/'portfolio_controls_protocol.json',{'registered_at':stamp(),
      'scope':'Adaptive mechanistic controls following portfolio pilot. Same confirmation episodes10..49, not an additional independent test split.',
      'selection':'Methods whose periodic/stalled pilot exceeded every fixed component by >=10pp.',
      'conditions':{'fast_periodic':'Rotate model seed0/1/2 every action step. Same three pretrained components.',
                    'action_mean':'Mean of all three clipped component actions at each step; three model queries per step.'},
      'limitations':'Different rollout states and action magnitudes can result. Three pretrained models are extra resources; a single-model algorithm comparison must account for them.'})
    write(state,{'status':'waiting_for_direction_confirmation','updated_at':stamp()});deadline=time.monotonic()+2400
    while read(root/'direction_confirmation_status.json')['status']!='completed':
        if time.monotonic()>deadline:raise TimeoutError('Prior phases did not complete.')
        time.sleep(10)
    choices=[x for x in read(root/'promotion_decisions.json')['decisions'] if x['promoted'] and x['kind']!='graph_policy']
    models=read(root/'inventory.json')['selected'];jobs=[x['id'] for x in models if x['seed']==0 and any(d['method']==x['method'] for d in choices)]
    if jobs:
        for kind in ('fast_periodic','action_mean'):
            phase='control_'+kind+'_cpu';write(state,{'status':'running','phase':phase,'updated_at':stamp()})
            subprocess.run([sys.executable,'-u','-m','diagnostics.runner','--campaign',str(root),
              '--source-name','portfolio_control_source','--phase','generalization_cpu','--cpu-workers','6',
              '--diagnostic',kind,'--tag',phase,'--episodes','40','--episode-start','10','--jobs',*jobs],check=True)
            if read(root/(phase+'_scheduler.json'))['status']!='completed':raise RuntimeError('Portfolio control failed.')
    write(state,{'status':'completed','finished_at':stamp(),'methods':[x['method'] for x in choices]})


if __name__=='__main__':main()

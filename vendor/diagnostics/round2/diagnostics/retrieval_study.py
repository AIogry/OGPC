"""Adaptive GCIVL training-transition retrieval probe; no new policy training."""
import argparse
import subprocess
import sys
from pathlib import Path
from .common import read,write,stamp
from .flat_study import paired_native


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    root=p.parse_args().campaign.resolve();state=root/'retrieval_study_status.json'
    if state.exists():raise FileExistsError(state)
    write(root/'adaptive_retrieval_protocol.json',{'registered_at':stamp(),
      'motivation':'GCIVL has no Q, so Q-action decoding cannot test its policy extraction. Use recorded training-transition V advantages with shared retrieval controls.',
      'models':'GCIVL PointMaze giant all3seeds; frozen1M weights; CPU original task/seed/goal/budget',
      'conditions':['retrieval_adv','retrieval_random','retrieval_mean'],'candidate_count':32,
      'pilot_episodes':'0..9 per task, already used for first-stage exploration',
      'confirmation_episodes':'10..49 per task if advantage selector gains >=10pp mean and improves at least2seeds',
      'limitation':'Exploratory adaptive addition, not preregistered before all observations. Retrieval uses train data only and no map-based action selection; neighbor transitions approximate current-state consequences.'})
    def run(name,decoder,episodes=10,start=0):
        write(state,{'status':'running','phase':name,'updated_at':stamp()})
        subprocess.run([sys.executable,'-u','-m','diagnostics.runner','--campaign',str(root),
          '--phase','flat_decode_cpu','--source-name','retrieval_source','--cpu-workers','3',
          '--decoder',decoder,'--episodes',str(episodes),'--episode-start',str(start),'--tag',name],check=True)
        if read(root/(name+'_scheduler.json'))['status']!='completed':raise RuntimeError('Retrieval worker failed.')
    for decoder in ('retrieval_adv','retrieval_random','retrieval_mean'):
        run('pilot_'+decoder+'_cpu',decoder)
    scores=[]
    for file in sorted((root/'pilot_retrieval_adv_cpu').glob('*/summary.json')):
        row=read(file);base=paired_native(root,row['job'],read(file.parent/'records.json'))
        scores.append({'job':row['job'],'native':base,'intervention':row['success_rate'],'delta':row['success_rate']-base})
    if len(scores)!=3:raise ValueError('Incomplete retrieval matrix.')
    promote=sum(x['delta'] for x in scores)/3>=.1-1e-12 and sum(x['delta']>0 for x in scores)>=2
    write(root/'retrieval_promotion.json',{'decided_at':stamp(),'pilot':scores,'promoted':promote})
    if promote:run('confirm_gcivl_retrieval_adv_cpu','retrieval_adv',40,10)
    write(state,{'status':'completed','finished_at':stamp(),'promoted':promote})


if __name__=='__main__':main()

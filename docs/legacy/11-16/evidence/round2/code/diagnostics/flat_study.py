"""Finite pilot and untouched-episode confirmation for flat-policy decoders."""
import argparse
import subprocess
import sys
from pathlib import Path
from .common import read,write,stamp


def paired_native(root,job,records):
    native={(r['task'],r['episode']):r for r in read(root/'native_cpu'/job/'records.json')}
    good=[]
    for row in records:
        base=native[(row['task'],row['episode'])]
        for name in ('env_seed','actor_seed','initial_state','goal'):
            if base[name]!=row[name]:raise ValueError('Counterfactual pairing differs.')
        good.append(base['success'])
    return sum(good)/len(good)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--campaign',type=Path,required=True)
    args=parser.parse_args();root=args.campaign.resolve();config=read(root/'config.json')
    status_file=root/'flat_study_status.json'
    if status_file.exists():raise FileExistsError(status_file)
    def phase(name,extra):
        write(status_file,{'status':'running','phase':name,'updated_at':stamp()})
        command=[sys.executable,'-u','-m','diagnostics.runner','--campaign',str(root),
                 '--source-name','rollout_source','--cpu-workers','4',*extra]
        subprocess.run(command,check=True)
        if read(root/(name+'_scheduler.json'))['status']!='completed':raise RuntimeError('Worker failure: '+name)
    phase('native_cpu',['--phase','native_cpu','--env-prefix','pointmaze'])
    decisions=[]
    for decoder in ('noise_iid','noise_hold10','random_local','q_local','q_grid'):
        name='pilot_'+decoder+'_cpu'
        phase(name,['--phase','flat_decode_cpu','--decoder',decoder,'--episodes','10','--tag',name])
        for method in ('crl','gciql','gcivl'):
            files=sorted((root/name).glob(method+'__*/summary.json'))
            if not files:continue
            if len(files)!=3:raise ValueError('Incomplete seed matrix.')
            rows=[]
            for file in files:
                summary=read(file);records=read(file.parent/'records.json')
                base=paired_native(root,summary['job'],records)
                rows.append({'job':summary['job'],'native':base,'intervention':summary['success_rate'],
                             'delta':summary['success_rate']-base})
            mean=sum(x['delta'] for x in rows)/3
            promote=mean>=.1-1e-12 and sum(x['delta']>0 for x in rows)>=2
            decisions.append({'decoder':decoder,'method':method,'pilot_seeds':rows,'mean_gain':mean,'promoted':promote})
    write(root/'promotion_decisions.json',{'decided_at':stamp(),'rule':config['promotion_rule'],'decisions':decisions})
    for decision in decisions:
        if not decision['promoted']:continue
        name='confirm_'+decision['method']+'_'+decision['decoder']+'_cpu'
        phase(name,['--phase','flat_decode_cpu','--decoder',decision['decoder'],
                    '--episodes','40','--episode-start','10','--tag',name,
                    '--jobs',*[r['job'] for r in decision['pilot_seeds']]])
    write(status_file,{'status':'completed','finished_at':stamp(),'pilot_conditions':5,
          'promoted_method_conditions':sum(d['promoted'] for d in decisions),
          'scope':'Finite exploratory pilot; selected decoders confirmed on disjoint episode indices if promoted.'})


if __name__=='__main__':main()

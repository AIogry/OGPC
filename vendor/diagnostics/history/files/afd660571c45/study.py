"""Run the registered finite inference campaign; stop on any failed phase."""
import argparse
from pathlib import Path
import subprocess
import sys
from .common import read, write, stamp


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--phases',nargs='+',default=['screen','native','goal_alias','oracle_route'])
    args=p.parse_args();root=args.campaign.resolve()
    write(root/'study_status.json',{'status':'running','started_at':stamp(),'phases':args.phases})
    for phase in args.phases:
        write(root/'study_status.json',{'status':'running','updated_at':stamp(),'active_phase':phase,'phases':args.phases})
        result=subprocess.run([sys.executable,'-u','-m','diagnostics.runner','--campaign',str(root),'--phase',phase])
        state=read(root/(phase+'_scheduler.json'))
        if result.returncode or state['status']!='completed':
            write(root/'study_status.json',{'status':'failed','updated_at':stamp(),'phase':phase,'returncode':result.returncode})
            raise SystemExit(1)
    write(root/'study_status.json',{'status':'completed','finished_at':stamp(),'phases':args.phases,
          'note':'Registered first-pass data collection only; mechanism interpretation and adaptive follow-up remain.'})


if __name__=='__main__':main()

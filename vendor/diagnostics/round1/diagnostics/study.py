"""Run the registered finite inference campaign; stop on any failed phase."""
import argparse
from pathlib import Path
import subprocess
import sys
from .common import read, write, stamp


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--phases',nargs='+',default=['screen','native_cpu','goal_alias_cpu','oracle_route_cpu'])
    p.add_argument('--source-name',default='analysis_source')
    p.add_argument('--status-name',default='study_status.json')
    p.add_argument('--cpu-workers',type=int,default=6)
    args=p.parse_args();root=args.campaign.resolve()
    status_path=root/args.status_name
    write(status_path,{'status':'running','started_at':stamp(),'phases':args.phases})
    for phase in args.phases:
        write(status_path,{'status':'running','updated_at':stamp(),'active_phase':phase,'phases':args.phases})
        result=subprocess.run([sys.executable,'-u','-m','diagnostics.runner','--campaign',str(root),'--phase',phase,
                               '--source-name',args.source_name,'--cpu-workers',str(args.cpu_workers)])
        state=read(root/(phase+'_scheduler.json'))
        if result.returncode or state['status']!='completed':
            write(status_path,{'status':'failed','updated_at':stamp(),'phase':phase,'returncode':result.returncode})
            raise SystemExit(1)
    write(status_path,{'status':'completed','finished_at':stamp(),'phases':args.phases,
          'note':'Registered first-pass data collection only; mechanism interpretation and adaptive follow-up remain.'})


if __name__=='__main__':main()

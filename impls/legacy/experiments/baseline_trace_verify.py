"""Verify completed traces in a declared cohort without replacing final audit files."""
import argparse
import json
from pathlib import Path
from impls.runtime.artifacts import read


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path);p.add_argument('--environment',action='append')
    p.add_argument('--split',help='Optional evaluation cohort, e.g. pilot or confirmation; includes its training dependencies.')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    root=a.root or Path(read(Path(__file__).resolve().parents[3]/'configs/legacy/baseline_mechanisms/baseline_actor_value_study.json')['run_root'])
    from impls.legacy.evaluation.baseline_verify import verify
    r=verify(root,environments=a.environment,output=a.output,evaluation_split=a.split)
    print(json.dumps({k:v for k,v in r.items() if k not in ('noncompleted_jobs','verified_evaluations')},ensure_ascii=False))
    print('Verified evaluation files:',len(r['verified_evaluations']))
    print('Noncompleted jobs in this cohort:',len(r['noncompleted_jobs']))


if __name__=='__main__':main()

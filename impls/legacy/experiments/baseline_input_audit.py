"""Run the independent original-input integrity audit for a registered study."""
import argparse
from pathlib import Path
import json
from impls.runtime.artifacts import read


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    root=args.root or Path(read(Path(__file__).resolve().parents[3]/'configs/legacy/baseline_mechanisms/baseline_actor_value_study.json')['run_root'])
    from impls.legacy.evaluation.research_inputs import verify_inputs
    r=verify_inputs(root,args.output)
    print(json.dumps({'passed':r['passed'],'models':r['original_models'],'code_sources':len(r['original_code_sources']),
        'datasets':len(r['original_datasets']),'packages':len(r['runtime_versions'])},ensure_ascii=False))


if __name__=='__main__':main()

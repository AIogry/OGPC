"""Prepare and run the bounded, preregistered high/low AWR isolation study."""
import argparse
from pathlib import Path
import shutil
import json
from impls.runtime.artifacts import freeze_diagnostics
from impls.runtime.artifacts import read,write,sha,stamp,status
from impls.legacy.experiments.baseline_actor_value_study import (
    FILES as CORE_FILES, spec, training_jobs, execute, predecessor_campaign, report,
)
from impls.legacy.utils.baseline_weight_isolation import ARMS

PROJECT=Path(__file__).resolve().parents[3]
CONFIG=PROJECT/'configs/legacy/baseline_mechanisms/baseline_weight_isolation.json'
FILES=sorted(set(CORE_FILES+[
    'configs/legacy/baseline_mechanisms/baseline_weight_isolation.json','impls/legacy/experiments/baseline_weight_isolation_study.py',
    'impls/legacy/utils/baseline_weight_isolation.py','tests/legacy/test_baseline_weight_isolation.py',
    'docs/experiments/baseline_weight_isolation_20261117.md']))


def prepare(config=CONFIG, root=None):
    cfg=read(config);root=Path(root or PROJECT / cfg['run_root']).resolve()
    if root.exists():raise FileExistsError(root)
    main=predecessor_campaign(cfg)
    inv=read(main/'inventory.json')
    selected=[r for r in inv['selected'] if r['method'] in cfg['methods'] and r['env'] in cfg['environments'] and r['seed'] in cfg['training_seeds']]
    if len(selected)!=3 or {r['seed'] for r in selected}!={0,1,2}:raise ValueError('Three original HIQL Point seeds required')
    if tuple(cfg['training_arms'])!=ARMS:raise ValueError('Protocol arm matrix changed')
    root.mkdir(parents=True);source=root/'source';source.mkdir()
    for rel in FILES:
        dst=source/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/rel,dst)
    freeze_diagnostics(source)
    manifest={p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}
    write(root/'source_manifest.json',manifest)
    cfg['run_root']=str(root);cfg['wait_for_campaign']=str(main)
    write(root/'config.json',cfg)
    write(root/'inventory.json',{**inv,'selected':selected,'selection_rationale':cfg['scope']})
    jobs=[spec('preflight',r['id'],'head_weight_isolation') for r in selected]
    gate=[j['id'] for j in jobs]
    for r in selected:
        jobs.append(spec('eval',r['id'],'native','confirmation',evaluation_split='confirmation'))
        for arm in ARMS:jobs.extend(training_jobs(r,arm,cfg,'confirmation'))
    updates=sum(j.get('steps',0) for j in jobs)
    if updates>cfg['maximum_training_updates'] or len({j['id'] for j in jobs})!=len(jobs):raise ValueError('Invalid bounded job matrix')
    write(root/'jobs.json',jobs)
    write(root/'campaign.json',{'created_at':stamp(),'authorization':'Active research goal authorizes bounded necessary controls; protocol recorded before supplementary training.',
        'config_sha256':sha(root/'config.json'),'source_manifest_sha256':sha(root/'source_manifest.json'),
        'preflight_gate':gate,'initial_jobs':len(jobs),'models':len(selected),
        'maximum_training_updates':updates,'fixed_conditions':list(ARMS),'predecessor':str(main)})
    status(root,'prepared',jobs=len(jobs),maximum_training_updates=updates)
    return root


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','execute','status','report','verify'])
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--root',type=Path)
    args=parser.parse_args();root=args.root or PROJECT / read(args.config)['run_root']
    if args.action=='prepare':print(prepare(args.config,args.root))
    elif args.action=='execute':execute(root)
    elif args.action=='report':print(report(root,paired=True))
    elif args.action=='verify':
        from impls.legacy.evaluation.baseline_verify import verify
        print(verify(root))
    else:print(json.dumps(read(root/('launcher.json' if (root/'launcher.json').exists() else 'status.json')),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

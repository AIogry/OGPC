"""Bounded value-weighted follow-up to the frozen planner supervision factorial."""
import argparse
from pathlib import Path
import shutil
import json
from impls.runtime.artifacts import baseline_artifact, freeze_diagnostics
from impls.runtime.artifacts import read,write,sha,stamp,status,dependencies
from impls.legacy.experiments.baseline_actor_value_study import FILES as CORE_FILES,spec,execute,report

PROJECT=Path(__file__).resolve().parents[3]
CONFIG=PROJECT/'configs/legacy/baseline_mechanisms/planner_value_supervision.json'
FILES=sorted(set(CORE_FILES+['configs/legacy/baseline_mechanisms/planner_value_supervision.json','impls/legacy/experiments/planner_value_study.py',
    'impls/legacy/utils/planner_value_supervision.py','impls/legacy/networks/baseline_planner.py',
    'docs/experiments/planner_value_supervision_20261117.md','tests/legacy/test_planner_value_supervision.py']))


def prepare(config=CONFIG,root=None):
    cfg=read(config);root=Path(root or PROJECT / cfg['run_root']).resolve();origin=baseline_artifact(cfg['source_campaign'])
    if root.exists():raise FileExistsError(root)
    if read(origin/'launcher.json')['status']!='completed':raise ValueError('Round4 must be completed')
    dependencies(origin)
    old=read(origin/'config.json')
    for key in ['planner_steps','planner_batch_size','planner_hidden_dims','planner_lr','planner_training_queries',
                'planner_validation_queries','planner_label_horizon','planner_route_lookahead','sampling_seed']:
        if cfg[key]!=old[key]:raise ValueError('Unmatched planner recipe: '+key)
    inv=read(origin/'inventory.json');selected=[r for r in inv['selected'] if r['method']=='coghp' and r['env']=='pointmaze-giant-navigate-v0']
    if len(selected)!=3 or {r['seed'] for r in selected}!={0,1,2}:raise ValueError('Original CoGHP Point seed matrix incomplete')
    root.mkdir(parents=True);source=root/'source';source.mkdir()
    for rel in FILES:
        dst=source/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/rel,dst)
    freeze_diagnostics(source)
    write(root/'source_manifest.json',{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()})
    shutil.copytree(origin/'planner_data',root/'planner_data')
    if sha(root/'planner_data/queries.npz')!=read(root/'planner_data/metadata.json')['queries_sha256']:
        raise ValueError('Original query bank checksum differs')
    cfg['run_root']=str(root);write(root/'config.json',cfg)
    write(root/'inventory.json',{**inv,'selected':selected,'selection_rationale':cfg['scope']})
    jobs=[spec('preflight',r['id'],'planner_weights') for r in selected];gate=[j['id'] for j in jobs]
    old_jobs={j['id']:j for j in read(origin/'jobs.json')};copied=[]
    for seed in cfg['planner_seeds']:
        model=next(r['id'] for r in selected if r['seed']==seed)
        jobs.append(spec('eval',model,'native','confirmation',evaluation_split='confirmation'))
        for variant in cfg['planner_variants']:
            control=spec('planner',f'seed{seed}',variant,seed=seed,steps=cfg['planner_steps'])
            if old_jobs.get(control['id'])!=control:raise ValueError('Original planner job differs')
            src=origin/'jobs'/control['id'];dst=root/'jobs'/control['id']
            if read(src/'status.json')['status']!='completed':raise ValueError('Original planner is incomplete')
            if sha(src/'planner.pkl')!=read(src/'planner.json')['sha256']:raise ValueError('Original planner checkpoint differs')
            protocol=read(src/'protocol.json')
            if protocol['queries_sha256']!=sha(root/'planner_data/queries.npz'):raise ValueError('Planner was trained on another query bank')
            shutil.copytree(src,dst)
            hashes={p.relative_to(src).as_posix():sha(p) for p in src.rglob('*') if p.is_file()}
            if any(sha(dst/k)!=h for k,h in hashes.items()):raise ValueError('Copied planner differs')
            copied.append({'id':control['id'],'source':str(src),'files_sha256':hashes})
            for condition in (variant,variant+'_awr'):
                pl=control if condition==variant else spec('planner',f'seed{seed}',condition,seed=seed,steps=cfg['planner_steps'])
                jobs.append(pl)
                jobs.append(spec('eval',model,condition,'confirmation',evaluation_split='confirmation',planner_job=pl['id'],requires=[pl['id']]))
    new_updates=sum(j['steps'] for j in jobs if j['kind']=='planner' and j['condition'].endswith('_awr'))
    if new_updates!=cfg['maximum_new_training_updates'] or len({j['id'] for j in jobs})!=len(jobs):raise ValueError('Supplement exceeds registered matrix')
    write(root/'jobs.json',jobs)
    write(root/'control_reuse.json',{'imported_at':stamp(),'source_root':str(origin),'jobs':copied,
        'scope':'All12 original unweighted networks copied and verified; no old evaluation outcomes reused for new episodes50..89.'})
    write(root/'campaign.json',{'created_at':stamp(),'config_sha256':sha(root/'config.json'),
        'source_manifest_sha256':sha(root/'source_manifest.json'),'initial_jobs':len(jobs),'preflight_gate':gate,
        'models':3,'reused_planners':12,'new_planners':12,'maximum_new_training_updates':new_updates,
        'authorization':'Active research goal permits preregistered bounded controls for a material supervision confound.'})
    status(root,'prepared',jobs=len(jobs),new_training_updates=new_updates);return root


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','execute','status','report','verify'])
    parser.add_argument('--config',type=Path,default=CONFIG);parser.add_argument('--root',type=Path)
    args=parser.parse_args();root=args.root or PROJECT / read(args.config)['run_root']
    if args.action=='prepare':print(prepare(args.config,args.root))
    elif args.action=='execute':execute(root)
    elif args.action=='report':print(report(root,paired=True))
    elif args.action=='verify':
        from impls.legacy.evaluation.baseline_verify import verify
        from impls.legacy.utils.planner_value_supervision import verify_queries
        print(verify(root));print(verify_queries(root))
    else:print(json.dumps(read(root/('launcher.json' if (root/'launcher.json').exists() else 'status.json')),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

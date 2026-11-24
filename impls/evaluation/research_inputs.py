"""Audit original baseline code, datasets, checkpoints and runtime versions."""
from pathlib import Path
from impls.utils.ogpc_sources import local_teacher_source
import importlib.metadata
from impls.utils.baseline_support import read,write,sha,stamp


def verify_inputs(root, output=None):
    root=Path(root);inv=read(root/'inventory.json');cfg=read(root/'config.json')
    selected=inv['selected'];sources={};files={};runtime={};models=[]
    environments=cfg.get('environments') or [cfg['environment']]
    wanted={e+s for e in environments for s in ('.npz','-val.npz')}
    for record in selected:
        original_source = record['source']; campaign=Path(record['campaign'])
        if original_source not in sources:
            source=local_teacher_source(record)
            campaign_file=campaign/'campaign.json'
            expected=inv['source_verification'][original_source]
            if sha(campaign_file)!=expected['manifest_sha256']:raise ValueError('Original campaign manifest changed')
            original=read(campaign_file);checked=0
            for relative,digest in original['source']['files'].items():
                p=(source/relative).resolve()
                if not p.is_relative_to(source) or sha(p)!=digest:raise ValueError('Original baseline code changed: '+relative)
                checked+=1
            sources[original_source]={'local_source':str(source),'code_signature':expected['source_signature'],'source_files_verified':checked,
                'campaign_manifest_sha256':sha(campaign_file)}
            for name,entry in expected['datasets'].items():
                if name not in wanted:continue
                if name in files:
                    if files[name]['sha256']!=entry['sha256']:raise ValueError('Baseline sources disagree on data')
                    continue
                p=Path(entry['path'])
                if p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256']:
                    raise ValueError('Original dataset changed: '+name)
                files[name]={'sha256':entry['sha256'],'bytes':entry['bytes']}
        if sha(record['checkpoint'])!=record['checkpoint_sha256']:
            raise ValueError('Original checkpoint changed: '+record['id'])
        artifacts=Path(record['artifacts'])
        if sha(artifacts/'flags.json')!=record['flags_sha256']:
            raise ValueError('Original flags changed: '+record['id'])
        reproduction=read(artifacts/'reproducibility.json')
        for package,version in reproduction['package_versions'].items():
            if package in runtime:
                if runtime[package]!=version:raise ValueError('Inconsistent original runtime requirements')
            else:
                current=importlib.metadata.version(package)
                if current!=version:raise ValueError(f'Runtime drift: {package}: {current} != {version}')
                runtime[package]=current
        models.append(record['id'])
    if set(files)!=wanted:raise ValueError('Not all registered train/validation files checked')
    result={'verified_at':stamp(),'passed':True,'original_models':len(models),'model_ids':models,
        'original_code_sources':sources,'original_datasets':files,'runtime_versions':runtime,
        'scope':'Live hashes checked against manifests recorded by the original baseline campaigns; covers code, six giant data files when all three environments are registered, original checkpoints and flags, and required Python package versions. Does not infer outcome quality from checksums.'}
    write(output or root/'analysis/original_input_audit.json',result)
    return result

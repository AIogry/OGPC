"""Prospective allocation of matched official Point and Ant Navigate tasks."""
import csv
import os
from pathlib import Path

import numpy as np

from impls.utils.baseline_support import read, sha, stamp, write


def historical_usage(root, additional_roots=(), *, all_bodies=False):
    root = Path(root).resolve()
    roots = {Path('/data/qijunrong/06-RL/offline-rl/exp'), Path('/home/eai/Research/CoGHP/impls/exp'),
             Path(__file__).resolve().parents[2] / 'impls/exp'}
    if 'OGPC_BASELINE_ARTIFACTS' in os.environ:
        roots.add(Path(os.environ['OGPC_BASELINE_ARTIFACTS']).expanduser())
    roots.update(Path(p).resolve() for p in additional_roots)
    used = set()
    ledgers = []
    named_count = 0
    named_ids = set()
    seen = set()
    for base in sorted(roots):
        for directory, dirs, names in os.walk(base):
            folder = Path(directory)
            if folder.resolve() == root:
                dirs.clear()
                continue
            dirs[:] = [d for d in dirs if d not in ('source','preparation_source','__pycache__','wandb','report_archive_20261117')
                       and not d.endswith('_source')]
            # Ambiguous names are included conservatively. Known other bodies and sizes are excluded.
            if not all_bodies and any(word in directory.lower() for word in ('pointmaze', 'humanoidmaze', 'antmaze-large', 'antmaze-medium', 'antmaze-small')):
                continue
            if 'episode.json' in names and folder.name.startswith('episode_') and folder.name[8:].isdigit():
                named_count += 1
                named_ids.add(int(folder.name[8:]))
            for name in ('records.json', 'eval_episodes.csv', 'episodes.csv', 'episode_results.csv', 'episodes.json', 'episode_allocation.json','official_bank.json'):
                if name not in names:
                    continue
                p = folder / name
                if p.resolve() in seen:
                    continue
                seen.add(p.resolve())
                if p.suffix == '.csv':
                    with p.open() as stream:
                        ids = extract_ids(csv.DictReader(stream))
                else:
                    rows = read(p)
                    if name == 'official_bank.json' and isinstance(rows,dict):
                        rows=rows.get('banks',{}).get('official',[])
                    elif name == 'episode_allocation.json' and all_bodies and isinstance(rows,dict):
                        rows = [r for body,cohorts in rows.items() if isinstance(cohorts,dict)
                                for cohort in cohorts.values() if isinstance(cohort,list) for r in cohort]
                    elif name == 'episode_allocation.json' and isinstance(rows,dict) and 'ant' in rows:
                        rows = [x for cohort in rows['ant'].values() for x in cohort]
                    elif isinstance(rows,dict):
                        rows = rows.get('records',rows.get('rows',[]))
                    ids = extract_ids(rows)
                if ids:
                    ledgers.append(dict(path=str(p),sha256=sha(p),episodes=sorted(ids)))
                    used.update(ids)
    if not ledgers:
        raise RuntimeError('Historical evaluation ledgers unavailable')
    used.update(named_ids)
    return used, dict(roots=list(map(str,sorted(roots))), ledgers=ledgers, individual_episode_directories=named_count,
                      individual_episode_ids=sorted(named_ids), previous_episode_ids=sorted(used))


def extract_ids(rows):
    result = set()
    for row in rows:
        if isinstance(row,dict):
            value = row.get('episode',row.get('episode_index'))
            if value is not None and str(value).isdigit():
                result.add(int(value))
    return result


def allocate(root, *, ant_first=600, bodies=('point','ant'), history_roots=()):
    root = Path(root)
    dest = root/'episode_allocation.json'
    if dest.exists():
        return read(dest)
    used, audit = historical_usage(root, history_roots)
    first = ant_first
    while used.intersection(range(first,first+20)):
        first += 1
    inv = read(root/'inventory.json')['selected']
    bases = {}
    for r in inv:
        base = read(Path(r['artifacts'])/'reproducibility.json')['eval_seed']
        if bases.setdefault(r['seed'],base) != base:
            raise ValueError('Methods have different evaluation streams for the same seed')
    def derive(*parts):
        return int(np.random.SeedSequence(parts).generate_state(1,dtype=np.uint32)[0])
    allocation = {}
    for body, start, count in [('point',310,40),('ant',first,20)]:
        if body not in bodies:
            continue
        allocation[body] = {}
        for seed,base in sorted(bases.items()):
            allocation[body][str(seed)] = [
                dict(task=t,episode=ep,env_seed=derive(derive(base,t),ep,0),actor_seed=derive(derive(base,t),ep,1))
                for t in range(1,6) for ep in range(start,start+count)]
    audit.update(registered_at=stamp(),selected_ant_first=first,selected_ant_last=first+19)
    write(root/'episode_usage_before.json',audit)
    allocation['historical_audit_sha256'] = sha(root/'episode_usage_before.json')
    write(dest,allocation)
    return allocation

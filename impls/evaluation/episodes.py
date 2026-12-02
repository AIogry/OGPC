"""Inventory previously allocated evaluation episodes."""
import csv
import os
from pathlib import Path
import numpy as np
from impls.runtime.artifacts import read, sha, stamp, write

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



def derive_seed(base_seed, *components):
    """Derive the original baseline uint32 seed for an independent stream."""
    entropy = [int(base_seed) & 0xFFFFFFFF]
    entropy.extend(int(component) & 0xFFFFFFFF for component in components)
    return int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint32)[0])

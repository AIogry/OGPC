from impls.evaluation.episodes import extract_ids, historical_usage
"""Prospective allocation of matched official Point and Ant Navigate tasks."""
import csv
import os
from pathlib import Path

import numpy as np

from impls.runtime.artifacts import read, sha, stamp, write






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

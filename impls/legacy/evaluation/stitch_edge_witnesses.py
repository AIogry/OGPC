"""Audit provenance of abstract edges along canonical stitch routes, offline."""
from pathlib import Path
import json
import argparse
from impls.legacy.evaluation.stitch_graph_value import solve, read_policy
import numpy as np


def audit(src, dst, edge, episode, cross, official_start, official_goal, hops):
    n = len(hops)
    edges = np.full((n, n), -1, dtype=np.int32)
    edges[src, dst] = np.arange(len(src))
    bits = [0] * len(src)
    for idx, ep in zip(edge.tolist(), episode.tolist()):
        bits[idx] |= 1 << ep
    witnessed = full = 0
    # The working intersection shrinks monotonically. Once empty no later
    # edge can make that prefix single-record-supported again.
    for k in np.argsort(cross[:, 1], kind="stable"):
        start, goal, waypoint = map(int, cross[k])
        assert start != waypoint
        common = -1
        while start != goal and common:
            after = int(hops[goal, start])
            assert after >= 0
            eid = edges[start, after]
            assert eid >= 0
            common &= bits[eid]
            start = after
            if start == waypoint and common:
                witnessed += 1
        full += bool(common)
    switches = []
    for i, goal in zip(official_start.tolist(), official_goal.tolist()):
        if i != goal and hops[goal, i] < 0:
            continue
        common, changes = -1, 0
        while i != goal:
            j = int(hops[goal, i])
            assert j >= 0
            marks = bits[edges[i, j]]
            if not common & marks:
                changes += 1
                common = marks
            else:
                common &= marks
            i = j
        switches.append(changes)
    return dict(cross_training_queries=len(cross),
                entire_route_has_single_record_witness=full,
                entire_route_requires_switch=len(cross)-full,
                four_m_prefix_has_single_record_witness=witnessed,
                four_m_prefix_requires_switch=len(cross)-witnessed,
                official_initializations=len(official_start),
                official_reachable=len(switches),
                reachable_routes_requiring_switch=int(np.count_nonzero(switches)),
                minimum_source_switches_min_median_max=np.quantile(switches,[0,.5,1]).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Input directory with value_check and evidence data')
    here = parser.parse_args().archive / 'evidence'
    with np.load(here.parent/'value_check'/'graph.npz',allow_pickle=False) as f:
        n=len(f['nodes']); src=f['edge_from'];dst=f['edge_to'];cost=f['edge_cost'].astype(np.float64)
    d,_=solve(n,src,dst,cost,'auto')
    h,_=read_policy(d,src,dst,cost)
    del d
    with np.load(here/'edge_witnesses.npz',allow_pickle=False) as f:
        start,goal=f['official_nodes'].T
        a=audit(src,dst,f['edge_idx'],f['episode_idx'],f['cross_query'],start,goal,h)
        a['official_with_ordered_1m_witness']=int(np.count_nonzero(f['ordered_1m_witness_counts']))
    assert a==json.loads((here/'discussion_audits.json').read_text())['stitch_route_provenance']
    print(json.dumps(a,indent=2))

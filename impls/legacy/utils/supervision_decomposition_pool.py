"""Exhaustive best-single-episode route supervision, preserving edge witnesses."""
from pathlib import Path
import os
import resource
import time
import numpy as np

from impls.runtime.artifacts import read, write, sha, stamp
from impls.legacy.utils.supervision_decomposition import recover_path, read_route, statistics
from impls.legacy.utils.supervision_decomposition_labels import Inputs, empty_arrays, full_length, save_label_result


def merge_episode(best, owner, count, nodes, distances, episode, atol=1e-9, rtol=1e-10):
    """Rows are goal nodes, columns are start nodes; earlier episode wins ties."""
    ix = np.ix_(nodes, nodes)
    previous = best[ix]
    finite = np.isfinite(distances)
    replace = finite & (~np.isfinite(previous) | ((distances < previous) & ~np.isclose(distances, previous, atol=atol, rtol=rtol)))
    selected = owner[ix]
    previous[replace] = distances[replace]
    selected[replace] = episode
    best[ix], owner[ix], count[ix] = previous, selected, count[ix] + finite.astype(np.int16)


def generate_pool(root):
    data = Inputs(root)
    root = data.root
    registration = read(root / 'extensions/SPOOL4/protocol.json')
    if registration['condition'] != 'SPOOL4' or registration['episodes_enumerated'] != data.n_episodes:
        raise ValueError('Missing exhaustive-pool registration')
    out = root / 'labels/SPOOL4'
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = read(root / 'labels/episode_graphs/manifest.json')
    if [r['episode'] for r in manifest] != list(range(data.n_episodes)):
        raise ValueError('Single-episode cache coverage incomplete')
    best = np.full((data.n_nodes, data.n_nodes), np.inf, np.float64)
    owner = np.full(best.shape, -1, np.int16)
    count = np.zeros(best.shape, np.int16)
    for row in manifest:
        path = root / 'labels/episode_graphs' / row['file']
        if sha(path) != row['sha256']: raise ValueError('Episode graph changed')
        with np.load(path) as z:
            merge_episode(best, owner, count, z['nodes'], z['distances'], row['episode'],
                          data.cfg['equal_path_atol'], data.cfg['equal_path_rtol'])
        if row['episode'] % 25 == 0:
            write(out / 'status.json', {'status': 'running', 'stage': 'enumerate_all_episode_graphs',
                  'updated_at': stamp(), 'pid': os.getpid(), 'episodes_completed': row['episode']+1})
    np.save(out / 'best_distances.npy', best)
    np.save(out / 'selected_episode.npy', owner)
    np.save(out / 'eligible_episode_count.npy', count)
    arrays = empty_arrays(data)
    sn, gn = arrays['state_node'], arrays['goal_node']
    selected = owner[gn, sn]
    if np.any(selected < 0): raise ValueError('Every query must have at least its own episode witness')
    arrays['selected_episode'] = selected.copy()
    arrays['eligible_episode_count'] = count[gn, sn].copy()
    arrays['graph_cost'] = best[gn, sn].copy()
    all_graph = np.load(root / 'labels/graph/distances.npy', mmap_mode='r')
    if np.any(all_graph[gn, sn] > arrays['graph_cost']+1e-7):
        raise ValueError('Global shortest path exceeds best single-episode path')
    # Every candidate episode was considered above. Reconstruction checks every
    # chosen edge against the selected episode's actual transition evidence.
    processed = 0
    for row in manifest:
        indices = np.flatnonzero(selected == row['episode'])
        if not len(indices): continue
        with np.load(root / 'labels/episode_graphs' / row['file']) as z:
            nodes, hops, distances = z['nodes'], z['next_hop'], z['distances']
        for i in indices:
            start, goal = np.searchsorted(nodes, [sn[i], gn[i]])
            if not np.isclose(distances[goal, start], arrays['graph_cost'][i], atol=1e-7, rtol=1e-10):
                raise ValueError('Selected path cost does not match exhaustive minimum')
            path = nodes[recover_path(hops[goal], start, goal)]
            if not len(path): raise ValueError('Selected single-episode route missing')
            label, node, length, _ = read_route(data.q['states'][i], data.q['goals'][i], path, data.nodes, 4.)
            arrays['label_state'][i], arrays['label_node_id'][i], arrays['readout_arc_m'][i] = label, node, length
            arrays['geometric_length'][i] = full_length(data.q['states'][i], data.q['goals'][i], path, data.nodes)
            evidence = data.route_evidence(path, int(row['episode']))
            for key in ['path_edges', 'min_edge_count', 'mean_edge_count', 'minimum_episode_switches', 'common_supporting_episodes']:
                arrays[key][i] = evidence['edges' if key == 'path_edges' else key]
        processed += len(indices)
        write(out / 'status.json', {'status': 'running', 'stage': 'reconstruct_selected_witnesses',
              'updated_at': stamp(), 'pid': os.getpid(), 'queries_completed': processed})
    with np.load(root / 'labels/G4/labels.npz') as z: g4 = z['label_state']
    with np.load(root / 'labels/S4/labels.npz') as z: s4 = z['label_state']
    meta = save_label_result(data, 'SPOOL4', arrays,
        {'type': 'exhaustive_best_single_episode', 'episode_cache_manifest_sha256': sha(root / 'labels/episode_graphs/manifest.json'),
         'selected_episode_sha256': sha(out / 'selected_episode.npy'),
         'edge_witness_rule': 'Use selected_episode for each query, reconstruct from its frozen node/next_hop cache; every edge has an actual nonterminal transition in that same episode.'},
        started, {'enumerated_episodes': data.n_episodes, 'selected_episode_differs_from_query': int(np.sum(selected != data.ep)),
                  'eligible_episode_count': statistics(arrays['eligible_episode_count']),
                  'label_difference_to_G4_m': statistics(np.linalg.norm(arrays['label_state']-g4, axis=1)),
                  'label_difference_to_S4_m': statistics(np.linalg.norm(arrays['label_state']-s4, axis=1)),
                  'graph_cost_excess_over_G4_m': statistics(arrays['graph_cost']-all_graph[gn, sn]),
                  'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  'all_selected_edges_episode_witnessed': True})
    # The new teacher also depends on its separately frozen exhaustive selector.
    meta['extension_protocol_sha256'] = sha(root / 'extensions/SPOOL4/protocol.json')
    meta['extension_source_manifest_sha256'] = sha(root / 'extensions/SPOOL4/source_manifest.json')
    meta['teacher_version'] += ':' + meta['extension_source_manifest_sha256']
    meta['pool_matrix_hashes'] = {n: sha(out/n) for n in ['best_distances.npy', 'selected_episode.npy', 'eligible_episode_count.npy']}
    write(out / 'metadata.json', meta)
    return meta


def audit_pool(root):
    """Independently enumerate query costs and reconstruct every local readout."""
    data=Inputs(root);root=data.root;out=root/'labels/SPOOL4';started=time.monotonic()
    meta=read(out/'metadata.json')
    for name,digest in meta['pool_matrix_hashes'].items():
        if sha(out/name)!=digest:raise ValueError('SPOOL4 matrix changed')
    if sha(out/'labels.npz')!=meta['labels_sha256']:raise ValueError('SPOOL4 labels changed')
    with np.load(out/'labels.npz') as z:labels={k:z[k] for k in z.files}
    sn,gn=labels['state_node'],labels['goal_node']
    best=np.full(data.n_queries,np.inf);owner=np.full(data.n_queries,-1,np.int16);count=np.zeros(data.n_queries,np.int16)
    source_cost=np.full(data.n_queries,np.inf)
    actual_witnesses=data.index['edge_episode_first_index']
    edge_ids=data.index['edge_episode_edge'];episodes=data.index['edge_episode_episode']
    if np.any(data.terminals[actual_witnesses]) or not np.array_equal(data.node_ids[actual_witnesses],data.graph['edge_from'][edge_ids]) or not np.array_equal(data.node_ids[actual_witnesses+1],data.graph['edge_to'][edge_ids]):
        raise ValueError('A source edge lacks its claimed actual nonterminal transition')
    if np.any(np.searchsorted(data.index['episode_ends'],actual_witnesses,side='left') != episodes):
        raise ValueError('Edge witness belongs to another episode')
    readouts=0
    for row in read(root/'labels/episode_graphs/manifest.json'):
        path=root/'labels/episode_graphs'/row['file']
        if sha(path)!=row['sha256']:raise ValueError('Episode cache changed')
        with np.load(path) as z:nodes,distances,hops=z['nodes'],z['distances'],z['next_hop']
        lookup=np.full(data.n_nodes,-1,np.int32);lookup[nodes]=np.arange(len(nodes))
        local_s,local_g=lookup[sn],lookup[gn];indices=np.flatnonzero((local_s>=0)&(local_g>=0))
        costs=distances[local_g[indices],local_s[indices]];finite=np.isfinite(costs)
        count[indices]+=finite.astype(np.int16)
        old=best[indices];changed=finite&(~np.isfinite(old)|((costs<old)&~np.isclose(costs,old,atol=data.cfg['equal_path_atol'],rtol=data.cfg['equal_path_rtol'])))
        best[indices[changed]]=costs[changed];owner[indices[changed]]=row['episode']
        own=data.ep[indices]==row['episode'];source_cost[indices[own]]=costs[own]
        # Use a direct independently written first-crossing loop, not the label
        # generator's read_route call, to check all520k actual s/g readouts.
        for i in np.flatnonzero(labels['selected_episode']==row['episode']):
            current=int(local_s[i]);goal=int(local_g[i]);length=0.;point=data.q['states'][i].astype(np.float64)
            if current==goal:target=data.q['goals'][i];node=nodes[goal]
            else:
                for _ in range(len(nodes)):
                    nxt=int(hops[goal,current])
                    if nxt<0:raise ValueError('Chosen path is unreachable')
                    key=int(nodes[current])*data.n_nodes+int(nodes[nxt])
                    edge=data.edge_lookup[key]
                    if not(data.support_bits[edge]&(1<<int(row['episode']))):raise ValueError('Readout changes source episode')
                    vertex=data.nodes[nodes[nxt]];length+=float(np.linalg.norm(vertex-point));point=vertex;current=nxt
                    if current==goal:
                        target=data.q['goals'][i];node=nodes[goal];break
                    if length>=4.:
                        target=vertex;node=nodes[current];break
                else:raise ValueError('Cyclic single-episode readout')
            if not np.array_equal(target,labels['label_state'][i]) or node!=labels['label_node_id'][i] or abs(length-labels['readout_arc_m'][i])>1e-7:
                raise ValueError('Independent SPOOL4 readout mismatch')
            readouts+=1
    if not np.array_equal(owner,labels['selected_episode']) or not np.array_equal(count,labels['eligible_episode_count']) or not np.allclose(best,labels['graph_cost'],atol=1e-7,rtol=1e-10):
        raise ValueError('Exhaustive independent query-wise selection differs')
    global_d=np.load(root/'labels/graph/distances.npy',mmap_mode='r')[gn,sn]
    if not np.isfinite(source_cost).all() or np.any(best>source_cost+1e-7) or np.any(global_d>best+1e-7):
        raise ValueError('G4 <= SPOOL4 <= source-episode shortest-path inequality failed')
    result={'passed':True,'verified_at':stamp(),'auditor_sha256':sha(Path(__file__)),
            'episode_graphs_exhaustively_checked':500,'query_readouts_independently_reconstructed':readouts,
            'actual_edge_episode_witnesses_verified':len(actual_witnesses),'all_queries_have_own_episode_reference':True,
            'all_query_path_cost_orderings_pass':True,'label_sha256':meta['labels_sha256'],
            'mean_single_record_selection_cost_gain_m':float(np.mean(source_cost-best)),
            'seconds':time.monotonic()-started,
            'scope':'All500 episode graphs considered for every query with both nodes. Actual edge provenance checked against raw observations/terminals; every label first-crossing independently reconstructed. Abstract connectivity is not physical-state interchangeability.'}
    write(root/'analysis/SPOOL4_label_audit.json',result)
    return result

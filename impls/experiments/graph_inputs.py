"""Register and verify graph inputs for the established Giant-Stitch protocol."""
from pathlib import Path
import tempfile
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from impls.graphs.empirical import RouteGraph, EmpiricalGraph as StitchGraph, _build_edges, _verify_edges
from impls.graphs.paths import canonical_paths, recover_path, read_route
from impls.data.episodes import episode_layout
from impls.utils.numeric import statistics
from impls.runtime.artifacts import baseline_artifact, read, sha, write
from impls.runtime.groups import config_identity, locked
STITCH_DIMS = {'point': (2, 2), 'ant': (29, 8), 'humanoid': (69, 21)}
STITCH_GRAPH_FILES = tuple(f'data_graph/{name}' for name in (
    'graph.npz', 'representatives.npy', 'distance_by_goal.npy', 'next_by_goal.npy'))

def _stitch_input(root, body):
    if body not in STITCH_DIMS:
        raise ValueError(f'Unknown Giant-Stitch body: {body}')
    cfg, parents = read(root/'config.json'), read(root/'parents.json')
    if (cfg['study_kind'] != 'giant_stitch_exact_g4' or cfg['graph_bin_m'] != .5
            or cfg['lookahead_m'] != 4 or cfg['attach_limit_m'] != 1
            or cfg['stitch_root'] != parents['stitch_root']):
        raise ValueError('Giant-Stitch graph configuration differs from the registered protocol')
    raw = parents['datasets'][body]['train']
    expected = Path(cfg['raw_directory']) / f'{body}maze-giant-stitch-v0.npz'
    if not expected.is_absolute() or Path(raw['path']).resolve() != expected.resolve():
        raise ValueError(f'{body} graph requires its own registered Giant-Stitch training file')
    return cfg, raw


def _verify_route_samples(routes, obs, terminals, lookahead=4.):
    rng = np.random.default_rng(20261124)
    starts = rng.choice(np.flatnonzero(~terminals), 256, replace=False)
    pairs = np.vstack((np.column_stack((starts, starts + 1)), rng.integers(len(obs), size=(256, 2))))
    states, goals = obs[pairs[:, 0]], obs[pairs[:, 1]]
    graph = routes.graph
    outside = obs[[0]].copy()
    outside[0, :2] = graph.nodes.min(axis=0) - 2*(graph.bin_width+graph.attach_limit)
    states, goals = (np.concatenate((states, outside, goals[:1], outside, goals[:1])),
                     np.concatenate((goals, goals[:1], outside, outside, goals[:1])))
    commands, info = routes.commands(states, goals,lookahead=lookahead)
    if (np.any(info['start_status'][:len(pairs)]) or np.any(info['goal_status'][:len(pairs)])
            or np.any(info['fallback'][:len(starts)])
            or not np.array_equal(info['start_status'][-4:], [2, 0, 2, 0])
            or not np.array_equal(info['goal_status'][-4:], [0, 2, 2, 0])
            or not np.array_equal(info['fallback'][-4:], [True, True, True, False])):
        raise ValueError('Known raw attachments, direct transitions, or fallback cases disagree')
    for k, (state, goal) in enumerate(zip(states, goals)):
        u, v = info['start_node'][k], info['goal_node'][k]
        path = recover_path(graph.hop[v], u, v) if min(u, v) >= 0 else ()
        command, node, span = goal, -1, 0.
        if len(path):
            _, node, span, _ = read_route(state[:2], goal[:2], path, graph.nodes,lookahead=lookahead)
            if node != v:
                command = routes.representatives[node]
        if (not np.array_equal(command, commands[k]) or info['landmark_node'][k] != node
                or bool(info['fallback'][k]) != (not len(path))
                or abs(span-info['route_span_m'][k]) > 1e-5):
            raise ValueError('Scalar route verification differs from batched Giant-Stitch lookup')
    empty = graph.bin_width * (np.argwhere(graph.lookup < 0) + graph.lower + .5)
    distance, nearest = graph.tree.query(empty)
    near = np.flatnonzero(distance <= graph.attach_limit)
    if len(near):
        attached = obs[[0]].copy()
        attached[0, :2] = empty[near[0]]
        node = nearest[near[0]]
        goal = routes.representatives[[node]]
        command, check = routes.commands(attached, goal)
        if check['start_node'][0] != node or check['start_status'][0] != 1 or not np.array_equal(command, goal):
            raise ValueError('Empty bin within one meter did not use the nearest representative')
    disconnected = ~np.isfinite(graph.distance)
    v, u = np.unravel_index(np.argmax(disconnected), disconnected.shape)
    if disconnected[v, u]:
        goal = routes.representatives[[v]]
        command, check = routes.commands(routes.representatives[[u]], goal)
        if not check['no_path'][0] or not check['fallback'][0] or not np.array_equal(command, goal):
            raise ValueError('Disconnected directed pair did not return its original goal')
    return {'raw_queries': len(pairs), 'explicit_unavailable_and_same_node_cases': 4,
            'explicit_accepted_nearest_case': bool(len(near)),
            'explicit_no_directed_path_case': bool(disconnected[v, u]),
            'no_directed_path': int(info['no_path'].sum()),
            'intermediate_landmarks': int(((~info['fallback']) & (info['landmark_node'] != info['goal_node'])).sum())}


def _historical_point_graph(cfg, raw, graph, routes, obs):
    root = Path(cfg.get('historical_point_root') or baseline_artifact(
        'impls/exp/baseline/action_g4_pointmaze_giant_stitch_20261118'))
    data, inputs = root/'data_graph', root/'inputs'
    config, protocol = read(root/'config.json'), read(root/'protocol.json')
    meta, paths, samples = read(data/'metadata.json'), read(data/'paths.json'), read(inputs/'summary.json')
    historical_raw = protocol['dataset_identity']['train']
    if (any(historical_raw[k] != raw[k] for k in ('sha256', 'bytes', 'episodes', 'transitions'))
            or meta['training_sha256'] != raw['sha256'] or samples['train_sha256'] != raw['sha256']
            or Path(meta['training_file']).resolve() != Path(raw['path']).resolve()
            or meta['bin_width_m'] != .5 or meta['minimum_observed_edge_count'] != 1
            or config['lookahead_m'] != 4 or config['attachment_limit_m'] != 1):
        raise ValueError('Historical Point graph provenance or extraction settings disagree')
    files = {
        'data_graph/graph.npz': meta['graph_sha256'],
        'data_graph/distance_by_goal.npy': paths['distances_sha256'],
        'data_graph/next_by_goal.npy': paths['next_by_goal_sha256'],
        'inputs/validation.npz': samples['splits']['validation']['sha256'],
    }
    if any(sha(root/key) != value for key, value in files.items()):
        raise ValueError('Historical Point graph or queries did not match frozen hashes')
    with np.load(data/'graph.npz', allow_pickle=False) as ref:
        if any(not np.array_equal(graph[key], ref[key]) for key in graph):
            raise ValueError('Historical Point representatives or witnessed edges differ from rebuilt graph')
    historical = StitchGraph(root)
    if not (np.array_equal(routes.graph.distance, historical.distance)
            and np.array_equal(routes.graph.hop, historical.hop)):
        raise ValueError('Historical Point directed distances or shortest path tie outcomes differ')
    compared = {}
    with np.load(inputs/'validation.npz', allow_pickle=False) as query:
        states = obs[query['start']]
        for which in ('same', 'mixed'):
            prefix = which+'_global_'
            landmark, info = routes.commands(states, obs[query[which+'_goal']])
            if (not np.array_equal(landmark, query[prefix+'xy'])
                    or not np.array_equal(info['start_node'], query['start_node'])
                    or not np.array_equal(info['goal_node'], query[which+'_goal_node'])
                    or not np.array_equal(info['landmark_node'], query[prefix+'node'])
                    or not np.array_equal(info['fallback'], query[prefix+'fallback'])
                    or not np.allclose(info['route_span_m'], query[prefix+'route_span'], atol=1e-12, rtol=0)):
                raise ValueError(f'Historical Point {which} validation readout differs')
            compared[which] = len(landmark)
    return {'root': str(root), 'training_identity_matches': True,
            'identical_graph_arrays': sorted(graph), 'identical_distance_and_hops': True,
            'matching_historical_validation_readouts': compared, 'historical_file_sha256': files,
            'decision': 'Use freshly rebuilt graph with the identical Point geometry and readout.'}


def _prepare_stitch_graph(folder, body, cfg, raw):
    source = Path(raw['path'])
    if source.stat().st_size != raw['bytes'] or sha(source) != raw['sha256']:
        raise ValueError(f'Registered Giant-Stitch training data changed: {source}')
    with np.load(source, allow_pickle=False) as z:
        obs, terminals = z['observations'], z['terminals']
        if not np.isin(terminals, [0, 1]).all() or z['actions'].shape != tuple(raw['actions']):
            raise ValueError('Unexpected raw action shape or non-binary episode boundaries')
    terminals = terminals.astype(bool)
    obs_dim, action_dim = STITCH_DIMS[body]
    if (obs.shape != (raw['rows'], obs_dim) or tuple(raw['observations']) != obs.shape
            or tuple(raw['actions']) != (len(obs), action_dim) or terminals.shape != (len(obs),)
            or obs.dtype != np.float32 or not np.isfinite(obs).all()):
        raise ValueError(f'Unexpected Giant-Stitch {body} training-file dimensions or observations')
    starts, ends, _ = episode_layout(terminals)
    if len(ends) != raw['episodes'] or (ends-starts).sum() != raw['transitions']:
        raise ValueError('Stitch training records disagree with the registered episode boundaries')
    width = cfg['graph_bin_m']
    attachment = cfg['attach_limit_m']
    graph = _build_edges(obs, terminals,width)
    _verify_edges(graph, obs, terminals,width)
    n = len(graph['nodes'])
    data = folder/'data_graph'
    data.mkdir()
    np.savez(data/'graph.npz', **graph)
    np.save(data/'representatives.npy', obs[graph['representative_indices']])
    a, b, costs = (graph[name] for name in ('edge_from', 'edge_to', 'edge_cost'))
    if not np.array_equal(costs, np.linalg.norm(graph['nodes'][a] - graph['nodes'][b], axis=1)):
        raise ValueError('Graph edge weights must equal representative-to-representative Euclidean distances')
    distance, hops = canonical_paths(n, a, b, costs, np.arange(n))
    np.save(data/'distance_by_goal.npy', distance)
    np.save(data/'next_by_goal.npy', hops)
    finite_pairs = int(np.isfinite(distance).sum())
    del distance, hops
    routes = RouteGraph.__new__(RouteGraph)
    routes._load(folder,bin_width=width,attach_limit=attachment)
    verification = _verify_route_samples(routes, obs, terminals,cfg['lookahead_m'])
    history = None
    if cfg['study_kind'] == 'giant_stitch_exact_g4' and body == 'point' and width == .5 and attachment == 1.:
        history = _historical_point_graph(cfg, raw, graph, routes, obs)
    components, labels = connected_components(csr_matrix((costs, (a, b)), shape=(n, n)),
                                              directed=True, connection='strong')
    summary = {'body': body, 'experiment': cfg['study_kind'], 'training_file': raw,
               'observation_dim': obs_dim, 'action_dim': action_dim,
               'episode_transition_lengths': statistics(ends-starts),
               'excluded_reset_transitions': len(ends)-1, 'nodes': n, 'directed_edges': len(a),
               'strong_components': components, 'largest_strong_component_nodes': int(np.bincount(labels).max()),
               'finite_directed_pairs': finite_pairs, 'max_edge_m': float(costs.max(initial=0)),
               'independently_witnessed_edges': len(a), 'graph_bin_m': width, 'attach_limit_m': attachment, 'lookahead_m': cfg['lookahead_m'],
               'tie_rule': 'Smallest original observation row for representative ties. Directed SciPy Dijkstra on sorted reverse CSR.',
               'verification': verification, 'point_historical_comparison': history,
               'files': {name: sha(folder/name) for name in STITCH_GRAPH_FILES}}
    if cfg.get('schema_version') == 2:
        summary['validation_readout'] = dict(lookahead_m=summary.pop('lookahead_m'),
                                             attach_limit_m=summary.pop('attach_limit_m'))
    write(folder/'summary.json', summary)
    return summary


def prepare_stitch_graph(root, body):
    """Atomically publish verified Giant-Stitch graph artifacts for a registered study."""
    root = Path(root)
    cfg, raw = _stitch_input(root, body)
    final = root/'inputs'/body
    if not final.exists():
        final.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f'.{body}-', dir=final.parent) as temporary:
            folder = Path(temporary)/body
            folder.mkdir()
            summary = _prepare_stitch_graph(folder, body, cfg, raw)
            folder.rename(final)
            return summary
    load_stitch_graph(root, body)
    return read(final/'summary.json')


def load_stitch_graph(root, body):
    """Verify the graph bytes and return the shared exact landmark interface."""
    root = Path(root)
    cfg, raw = _stitch_input(root, body)
    inputs = root/'inputs'/body
    manifest = inputs/'summary.json'
    summary = read(manifest)
    if (summary['body'] != body or summary['experiment'] != cfg['study_kind']
            or summary['training_file'] != raw or summary['observation_dim'] != STITCH_DIMS[body][0]
            or summary['action_dim'] != STITCH_DIMS[body][1]
            or set(summary['files']) != set(STITCH_GRAPH_FILES)
            or any(sha(inputs/name) != digest for name, digest in summary['files'].items())):
        raise ValueError(f'Giant-Stitch {body} graph identity or artifact bytes differ')
    routes = RouteGraph(root, body)
    n = summary['nodes']
    if (routes.representatives.shape != (n, summary['observation_dim'])
            or routes.graph.hop.shape != (n, n) or routes.graph.distance.shape != (n, n)):
        raise ValueError(f'Giant-Stitch {body} graph cached array dimensions differ')
    routes.identity = sha(manifest)
    return routes


def prepare_variant(cache_root, body, condition, raw):
    """Cache only the construction settings; control distances belong to evaluations."""
    import inspect
    from impls.graphs import empirical, paths
    from impls.data import episodes

    construction = dict(body=body,training_sha256=raw['sha256'],graph_bin_m=float(condition['graph_bin_m']),
                        representative='nearest observed XY to within-bin observation mean, then earliest row',
                        edges='observed nonterminal directed transitions',cost='representative Euclidean distance',
                        implementation={module.__name__:sha(inspect.getfile(module))
                                        for module in (empirical,paths,episodes)},builder_sha256=sha(__file__))
    ident = config_identity(construction)
    root = Path(cache_root)/body/ident
    with locked(root.parent/(ident+'.lock')):
        if not root.exists():
            with tempfile.TemporaryDirectory(dir=root.parent,prefix='.graph-') as temporary:
                folder=Path(temporary)/'graph';folder.mkdir()
                # This fixed probe is graph validation; actual controls are recorded by each condition.
                settings=dict(schema_version=2,study_kind='graph_evaluation',graph_bin_m=construction['graph_bin_m'],
                              attach_limit_m=1.,lookahead_m=4.)
                _prepare_stitch_graph(folder,body,settings,raw)
                write(folder/'construction.json',construction)
                folder.rename(root)
        if read(root/'construction.json') != construction:
            raise ValueError('Cached graph construction identity changed')
        summary=read(root/'summary.json')
        if (summary['graph_bin_m'] != construction['graph_bin_m'] or summary['training_file']['sha256'] != raw['sha256']
                or any(sha(root/name)!=digest for name,digest in summary['files'].items())):
            raise ValueError(f'Cached graph files changed: {root}')
    return dict(path=str(root.resolve()),construction_id=ident,graph_bin_m=construction['graph_bin_m'],
                summary_sha256=sha(root/'summary.json'),construction_sha256=sha(root/'construction.json'))

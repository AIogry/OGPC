"""Prospective physical task bank for frozen Ant Giant-Navigate policies."""
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from impls.evaluation.giant_tasks import _archive_env
from impls.evaluation.supervision_execution_snapshots import time_limit
from impls.utils.ant_stitch_questions import crosses_wall, giant_wall_boxes
from impls.utils.baseline_support import baseline_artifact, read, sha, stamp, use_local_diagnostics, write
from impls.utils.supervision_decomposition import episode_layout


PHASES = {'screen': 0, 'confirm': 1}
STREAMS = dict(cell=0, anchor=1, sector=2, donor=3, donor_row=4, env=5, actor=6)
MAX_PROPOSALS = 1000
GRAZE_TOL = 1e-6
WALL_PENETRATION = -.01
STATIONARY_SPEED = .1
CONDITIONS = ('reset_body_at_anchor', 'recorded_body_at_anchor')


def _sha256(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def _full_pair_key(observation, goal):
    return _sha256(np.stack((observation, goal)).astype('<f8', copy=False))


def _rng(keys, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([*keys, STREAMS[stream]])))


def _key(keys, stream):
    return np.random.SeedSequence([*keys, STREAMS[stream]]).generate_state(1, dtype=np.uint32)[0]


def _integration(raw):
    import mujoco

    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(raw.model, spec), np.float64)
    mujoco.mj_getState(raw.model, raw.data, state, spec)
    return state


def _apply_integration(raw, integration):
    import mujoco

    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(raw.model, raw.data, integration, spec)
    mujoco.mj_forward(raw.model, raw.data)
    # Derived physics is refreshed, then warm-start/control state is reinstated.
    mujoco.mj_setState(raw.model, raw.data, integration, spec)


def _pack_rng(generator):
    rng = generator.bit_generator.state
    if rng['bit_generator'] != 'PCG64':
        raise ValueError('Expected native Gymnasium PCG64')
    a, b = rng['state']['state'], rng['state']['inc']
    mask = (1 << 64) - 1
    return np.array([a & mask, a >> 64, b & mask, b >> 64, rng['has_uint32'], rng['uinteger']], np.uint64)


def _unpack_rng(packed):
    a, b, c, d, has_uint32, uinteger = map(int, packed)
    return {'bit_generator': 'PCG64', 'state': {'state': a | (b << 64), 'inc': c | (d << 64)},
            'has_uint32': has_uint32, 'uinteger': uinteger}


def restore_start(env, bank, index, arm):
    """Restore the registered goal/RNG, contacts and full integration fields."""
    if not bank['valid'][index]:
        raise ValueError('Cannot restore an invalid geometry slot')
    limit = time_limit(env)
    seed = int(bank['env_seed'][index])
    if limit._elapsed_steps is None:
        env.reset(seed=seed)
    raw = env.unwrapped
    task = int(bank['reset_task_id'][index])
    raw.cur_task_id = task
    raw.cur_task_info = raw.task_infos[task - 1]
    raw.set_goal(goal_xy=bank['goal_xy'][index].copy())
    raw.np_random.bit_generator.state = _unpack_rng(bank['rng_state'][index])
    raw._np_random_seed = seed
    integration = bank['integration_states'][index, arm]
    _apply_integration(raw, integration)
    limit._elapsed_steps = 0
    observation = raw.get_ob()
    if (not np.array_equal(observation, bank['initial_observations'][index, arm]) or
        not np.array_equal(raw.get_xy(), bank['anchor_xy'][index]) or
        not np.array_equal(raw.cur_goal_xy, bank['goal_xy'][index]) or
        not np.array_equal(_integration(raw), integration)):
        raise ValueError('Restored Ant physics does not match frozen snapshot')
    return observation


def _historical_exclusions(cfg):
    """Record complete prior observation pairs without reading policy outcomes."""
    scale = Path(cfg['inventory']).parent / 'cohorts/antmaze'
    if not scale.is_dir():
        scale = baseline_artifact(scale)
    origin = Path(cfg['validation_archive']).parent.parent.parent / 'exp/baseline'
    witness = origin / 'diagnostics_20261115_giant_checkpoint/local_witness_cpu'
    paths = [(path, 'scale', 'initial_state') for path in sorted(scale.glob('*.json'))]
    paths += [(path, 'action_replay_witness', 'initial') for path in
              sorted(witness.glob('*__antmaze-giant-navigate-v0__s*/cases.json'))]
    if not any(kind == 'scale' for _, kind, _ in paths) or not any(
        kind == 'action_replay_witness' for _, kind, _ in paths
    ):
        raise FileNotFoundError('The registered historical scale/witness references are required')
    evidence, excluded = [], {}
    for path, kind, field in paths:
        path = path.resolve()
        rows = read(path)
        evidence.append(dict(path=str(path), kind=kind, rows=len(rows), sha256=sha(path)))
        for i, row in enumerate(rows):
            observation, goal = np.asarray(row[field], float), np.asarray(row['goal'], float)
            if observation.shape != (29,) or goal.shape != (29,):
                raise ValueError(f'Unexpected historical Ant pair in {path}')
            key = _full_pair_key(observation, goal)
            pair = excluded.setdefault(key, dict(sha256=key, initial=observation, goal=goal, sources=[]))
            pair['sources'].append((len(evidence) - 1, i))
    return excluded, dict(
        comparison='Ordered exact 29D start observation and 29D goal converted to little-endian float64',
        files=evidence, distinct_pairs=len(excluded), pairs=sorted(excluded.values(), key=lambda row: row['sha256']),
        archive_history=dict(
            used_in_action_replay_witness=True,
            witness_goals='Physical endpoints of recorded-action replay from held-out anchors',
            scale_goals='Native reset-generated endpoints',
            dynamics_prediction='Same held-out archive was used for separate dynamics prediction windows; no policy target pairs',
            split_scope='Independent draws conditional on this previously used finite held-out archive',
        ),
    )


def _archive(cfg):
    path = Path(cfg['validation_archive'])
    if sha(path) != cfg['validation_sha256']:
        raise ValueError('Frozen validation archive digest differs')
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in ('qpos', 'qvel', 'observations', 'terminals')}
    starts, ends, ep = episode_layout(data['terminals'])
    n = len(ep)
    if (len(starts) != cfg['screen_validation_episodes'] + cfg['confirm_validation_episodes'] or
        data['qpos'].shape != (n, 15) or data['qvel'].shape != (n, 14) or
        data['observations'].dtype != np.float32 or
        not np.array_equal(np.column_stack((data['qpos'], data['qvel'])), data['observations']) or
        not np.isfinite(data['observations']).all()):
        raise ValueError('Ant validation layout or 29D observation identity mismatch')
    data.update(starts=starts, ends=ends, episode=ep, xy=data['qpos'][:, :2].astype(np.float64))
    return data


class Geometry:
    def __init__(self, env, data):
        from diagnostics.geometry import MazeGraph

        self.graph = graph = MazeGraph(env)
        self.cells = np.asarray(graph.cells, np.int16)
        if graph.unit != 4.:
            raise ValueError('Expected registered Giant 4 m maze geometry')
        self.walls = giant_wall_boxes()
        native_walls = np.argwhere(graph.maze == 1)[:, ::-1] * graph.unit - graph.offset
        if not np.array_equal(self.walls, np.stack((native_walls - graph.unit / 2, native_walls + graph.unit / 2),
                                                   axis=1)):
            raise ValueError('Frozen wall boxes disagree with actual simulator grid')
        self.expanded = self.walls + np.array([[-GRAZE_TOL], [GRAZE_TOL]])
        self.contracted = self.walls - np.array([[-GRAZE_TOL], [GRAZE_TOL]])
        self.rows = np.floor((data['xy'] + graph.offset + .5 * graph.unit) / graph.unit).astype(int)[:, ::-1]
        self.free_rows = np.array([graph.free(cell) for cell in self.rows], bool)
        self.cell_lookup = {tuple(cell): i for i, cell in enumerate(self.cells)}
        lo, hi = self.cells.min(axis=0), self.cells.max(axis=0)
        coarse = np.minimum((3 * (self.cells - lo)) // (hi - lo + 1), 2)
        self.regions = coarse[:, 0] * 3 + coarse[:, 1]
        self.grid_paths = {}
        self.wall_mask = np.array([(env.unwrapped.model.geom(i).name or '').startswith('block_')
                                   for i in range(env.unwrapped.model.ngeom)])

    def wall_penetration(self, raw):
        if raw.data.ncon == 0:
            return 0.
        geoms = raw.data.contact.geom
        valid = (geoms >= 0).all(axis=1)
        geoms = geoms[valid]
        walls = self.wall_mask[geoms]
        bodies = raw.model.geom_bodyid[geoms] != 0
        implicated = (walls & bodies[:, ::-1]).any(axis=1)
        return float(np.min(raw.data.contact.dist[valid][implicated], initial=0.))

    def annotation(self, a, g, data, restored, cell_number):
        a_xy, g_xy = data['xy'][a], data['xy'][g]
        start, goal = self.cells[cell_number], self.rows[g]
        key = tuple(start), tuple(goal)
        if key not in self.grid_paths:
            path = self.graph.path(a_xy, g_xy)
            directions = np.diff(np.array(path), axis=0)
            turns = int(np.any(directions[1:] != directions[:-1], axis=1).sum())
            self.grid_paths[key] = (len(path) - 1, turns)
        steps, turns = self.grid_paths[key]
        displacement = g_xy - a_xy
        distance = float(np.linalg.norm(displacement))
        velocity = restored[:, 15:17]
        speeds = np.linalg.norm(velocity, axis=1)
        projection = velocity @ (displacement / distance)
        return dict(start_cell=start, goal_cell=goal, region=self.regions[cell_number],
                    distance=distance, initial_speed=speeds, velocity_alignment=projection,
                    near_stationary=speeds <= STATIONARY_SPEED,
                    reverse_velocity=(speeds > STATIONARY_SPEED) & (projection < 0.),
                    crosses_wall=crosses_wall(a_xy, g_xy, self.walls),
                    wall_grazing=(crosses_wall(a_xy, g_xy, self.expanded) and
                                  not crosses_wall(a_xy, g_xy, self.contracted)),
                    grid_steps=steps, turn_count=turns)


class PhasePopulation:
    def __init__(self, data, geometry, episodes):
        active = np.isin(data['episode'], episodes) & geometry.free_rows
        row = np.arange(len(active))
        middle = active & (row > data['starts'][data['episode']]) & (row < data['ends'][data['episode']])
        self.rows = np.flatnonzero(active)
        self.anchors = [np.flatnonzero(middle & np.all(geometry.rows == cell, axis=1)) for cell in geometry.cells]
        self.tree = cKDTree(data['xy'][self.rows])
        self.data = data

    def sample_goal(self, anchor, sector, lo, hi, keys, nsector):
        xy, eps = self.data['xy'], self.data['episode']
        # Round the broad phase radius upward by one ULP; the exact shell is reapplied in float64.
        nearby = self.tree.query_ball_point(xy[anchor], np.nextafter(hi, np.inf), return_sorted=True)
        rows = self.rows[nearby]
        delta = xy[rows] - xy[anchor]
        dist = np.linalg.norm(delta, axis=1)
        angles = np.mod(np.arctan2(delta[:, 1], delta[:, 0]), 2. * np.pi)
        octants = np.minimum((angles * (nsector / (2. * np.pi))).astype(int), nsector - 1)
        eligible = rows[(eps[rows] != eps[anchor]) & (lo < dist) & (dist <= hi) & (octants == sector)]
        if not len(eligible):
            return None
        donors = np.unique(eps[eligible])
        donor = _rng(keys, 'donor').choice(donors)
        return int(_rng(keys, 'donor_row').choice(eligible[eps[eligible] == donor]))


def _snapshots(env, data, geometry, anchor, goal, seed):
    observation, info = env.reset(seed=int(seed))
    raw = env.unwrapped
    if not np.array_equal(observation, raw.get_ob()) or time_limit(env)._elapsed_steps != 0:
        raise ValueError('Native reset observation or elapsed steps differ')
    reset_state = _integration(raw)
    rng_state = _pack_rng(raw.np_random)
    reset_task_id = raw.cur_task_id
    anchor_xy, goal_xy = data['xy'][anchor], data['xy'][goal]
    raw.set_goal(goal_xy=goal_xy.copy())
    expected_reset = np.array(observation, dtype=np.float64)
    expected_reset[:2] = anchor_xy
    raw.set_state(expected_reset[:15], expected_reset[15:])
    restored_reset = raw.get_ob()
    if not np.isfinite(restored_reset).all():
        return None, 'nonfinite_reset'
    if not np.array_equal(restored_reset, expected_reset):
        raise ValueError('Moving reset body changed a non-XY state field')
    reset_physics = _integration(raw)
    penetration = geometry.wall_penetration(raw)
    if penetration < WALL_PENETRATION:
        return None, 'wall_penetration_reset'
    _apply_integration(raw, reset_state)
    raw.set_state(data['qpos'][anchor].astype(float), data['qvel'][anchor].astype(float))
    restored_recorded = raw.get_ob()
    if (not np.array_equal(restored_recorded, data['observations'][anchor]) or
        not np.array_equal(raw.cur_goal_xy, goal_xy) or not np.array_equal(raw.get_xy(), anchor_xy)):
        raise ValueError('Physical recording or target identity restored incorrectly')
    recorded_physics = _integration(raw)
    if not np.isfinite(reset_physics).all() or not np.isfinite(recorded_physics).all():
        return None, 'nonfinite_integration'
    return dict(initial_observations=np.stack((restored_reset, restored_recorded)),
                integration_states=np.stack((reset_physics, recorded_physics)),
                rng_state=rng_state, reset_task_id=reset_task_id,
                wall_contact_depth=np.array([penetration, geometry.wall_penetration(raw)])), None


def _arrays(slots, state_size):
    field_types = {
        'case_id': np.int64, 'slot': np.int32, 'valid': bool, 'attempt_count': np.int16,
        'anchor_row': np.int32, 'goal_row': np.int32, 'anchor_episode': np.int16,
        'goal_episode': np.int16, 'env_seed': np.uint32, 'actor_seed': np.uint32,
        'reset_task_id': np.int16, 'sector': np.int8, 'region': np.int8,
        'distance': np.float64, 'excess_distance': np.float64, 'crosses_wall': bool,
        'wall_grazing': bool, 'grid_steps': np.int16, 'turn_count': np.int16, 'goal_sha256': 'U64',
    }
    result = {key: np.zeros(slots, dtype=kind) for key, kind in field_types.items()}
    for key, shape, kind in (
        ('goal_observation', (29,), np.float32), ('anchor_xy', (2,), np.float64), ('goal_xy', (2,), np.float64),
        ('initial_observations', (2, 29), np.float64), ('integration_states', (2, state_size), np.float64),
        ('integration_sha256', (2,), 'U64'), ('rng_state', (6,), np.uint64),
        ('start_cell', (2,), np.int16), ('goal_cell', (2,), np.int16),
        ('initial_speed', (2,), np.float64), ('velocity_alignment', (2,), np.float64),
        ('near_stationary', (2,), bool), ('reverse_velocity', (2,), bool), ('wall_contact_depth', (2,), np.float64),
    ):
        result[key] = np.zeros((slots, *shape), dtype=kind)
    for key in ('anchor_row', 'goal_row', 'anchor_episode', 'goal_episode', 'sector', 'region'):
        result[key].fill(-1)
    return result


def _bank_shell(directory, cfg, data, geometry, env, population, exclusions, phase, shell, spec_sha):
    name = f'{phase}_shell_{shell:02d}'
    receipt_path = directory / f'{name}.json'
    if receipt_path.is_file():
        saved = read(receipt_path)
        if (saved['spec_sha256'] != spec_sha or
            any(sha(directory / name) != digest for name, digest in saved['files'].items())):
            raise ValueError(f'Existing bank shell differs from frozen inputs: {name}')
        return saved
    started = time.monotonic()
    n = cfg['screen_cases_per_shell'] if phase == 'screen' else cfg['borderline_total_cases']
    main = n if phase == 'screen' else cfg['confirm_cases_per_shell']
    lo, hi = cfg['distance_edges_m'][shell:shell + 2]
    state = _integration(env.unwrapped)
    output = _arrays(n, len(state))
    output['slot'][:] = np.arange(n)
    phase_code = PHASES[phase]
    output['case_id'][:] = 1_000_000 * phase_code + 10_000 * shell + output['slot']
    num_sectors = cfg['angle_sectors']
    proposals = np.zeros((len(geometry.cells), num_sectors), np.int32)
    accepted = np.zeros_like(proposals)
    rejected = Counter()
    rejection_path = directory / f'rejections_{name}.jsonl.gz'
    tmp_rejections = rejection_path.with_suffix('.tmp')
    physical_reset_count = 0
    with (tmp_rejections.open('wb') as stream,
          gzip.GzipFile(fileobj=stream, filename='', mode='wb', mtime=0) as zipped,
          io.TextIOWrapper(zipped, encoding='utf-8') as ledger):
        for slot in range(n):
            for attempt in range(MAX_PROPOSALS):
                keys = (cfg['bank_seed'], phase_code, shell, slot, attempt)
                cell = int(_rng(keys, 'cell').integers(len(geometry.cells)))
                sector = int(_rng(keys, 'sector').integers(num_sectors))
                proposals[cell, sector] += 1
                anchors = population.anchors[cell]
                anchor = int(_rng(keys, 'anchor').choice(anchors)) if len(anchors) else None
                goal = population.sample_goal(anchor, sector, lo, hi, keys, num_sectors) if anchor is not None else None
                proposed = None
                if anchor is None:
                    reason = 'no_anchor_in_cell'
                elif goal is None:
                    reason = 'no_goal_in_shell_sector'
                elif _full_pair_key(data['observations'][anchor], data['observations'][goal]) in exclusions:
                    reason = 'historical_full_pair'
                else:
                    env_seed, actor_seed = _key(keys, 'env'), _key(keys, 'actor')
                    physical_reset_count += 1
                    proposed, reason = _snapshots(env, data, geometry, anchor, goal, env_seed)
                    if (reason is None and
                        _full_pair_key(proposed['initial_observations'][0], data['observations'][goal]) in exclusions):
                        reason = 'historical_full_pair'
                if reason is not None:
                    rejected[reason] += 1
                    ledger.write(json.dumps(dict(case_id=int(output['case_id'][slot]), attempt=attempt,
                                                 cell=geometry.cells[cell].tolist(), sector=sector,
                                                 anchor_row=anchor, goal_row=goal, reason=reason),
                                            separators=(',', ':')) + '\n')
                    continue
                anchor_xy, goal_xy = data['xy'][anchor], data['xy'][goal]
                metadata = geometry.annotation(anchor, goal, data, proposed['initial_observations'], cell)
                if not lo < metadata['distance'] <= hi or metadata['distance'] <= cfg['success_radius_m']:
                    raise ValueError('Final physical distance falls outside the frozen shell')
                target = data['observations'][goal]
                fields = dict(proposed, **metadata, valid=True, attempt_count=attempt + 1,
                              sector=sector, anchor_row=anchor, goal_row=goal,
                              anchor_episode=data['episode'][anchor], goal_episode=data['episode'][goal],
                              env_seed=env_seed, actor_seed=actor_seed, goal_observation=target,
                              anchor_xy=anchor_xy, goal_xy=goal_xy, goal_sha256=_sha256(target),
                              integration_sha256=[_sha256(x) for x in proposed['integration_states']],
                              excess_distance=metadata['distance'] - cfg['success_radius_m'])
                for key, value in fields.items():
                    output[key][slot] = value
                accepted[cell, sector] += 1
                break
            else:
                output['attempt_count'][slot] = MAX_PROPOSALS
    tmp_rejections.replace(rejection_path)
    path = directory / f'{name}.npz'
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as handle:
        np.savez_compressed(handle, **output)
    temp.replace(path)
    valid = output['valid']
    ids = np.stack((output['anchor_row'][valid], output['goal_row'][valid]), axis=1)
    if (int(proposals.sum()) != int(accepted.sum()) + sum(rejected.values()) or
        int(accepted.sum()) != int(valid.sum())):
        raise ValueError('Geometry proposal accounting mismatch')
    receipt = dict(phase=phase, shell=shell, lower=lo, upper=hi, path=path.name, sha256=sha(path),
                   spec_sha256=spec_sha, slots=n, valid=int(valid.sum()), prefix_main_valid=int(valid[:main].sum()),
                   zero_step_accepted=0, cells=geometry.cells, proposal_counts=proposals, accepted_counts=accepted,
                   proposal_rejections=dict(rejected), distinct_row_pairs=len(np.unique(ids, axis=0)),
                   anchor_episode_use=np.bincount(output['anchor_episode'][valid], minlength=len(data['starts'])),
                   goal_episode_use=np.bincount(output['goal_episode'][valid], minlength=len(data['starts'])),
                   native_resets=physical_reset_count, stabilization_controls=5 * physical_reset_count,
                   wall_seconds=time.monotonic() - started,
                   files={path.name: sha(path), rejection_path.name: sha(rejection_path)})
    write(receipt_path, receipt)
    print(f'Frozen {phase} shell {shell}: {valid.sum()}/{n}, {receipt["wall_seconds"]:.2f}s', flush=True)
    return receipt


def load_bank_shell(root, phase, shell):
    path = Path(root) / 'bank' / f'{phase}_shell_{shell:02d}.npz'
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def prepare_bank(root, cfg):
    """Freeze both physical starts of every primary and reserve draw before policy scores."""
    root = Path(root)
    directory = root / 'bank'
    directory.mkdir(exist_ok=True)
    manifest = directory / 'manifest.json'
    if manifest.is_file():
        result = read(manifest)
        for name, digest in result['files'].items():
            if sha(directory / name) != digest:
                raise ValueError(f'Frozen bank artifact changed: {name}')
        return result
    if tuple(cfg['start_conditions']) != CONDITIONS or cfg['borderline_total_cases'] >= 10_000:
        raise ValueError('Invalid Ant snapshot arm order or case ID span')
    data = _archive(cfg)
    exclusions, evidence = _historical_exclusions(cfg)
    study_rng = np.random.Generator(np.random.PCG64(cfg['bank_seed']))
    ids = study_rng.permutation(len(data['starts']))
    cutoff = cfg['screen_validation_episodes']
    episode_ids = dict(screen=ids[:cutoff], confirm=ids[cutoff:])
    spec = dict(
        validation_sha256=cfg['validation_sha256'], config_sha256=sha(root / 'config.json'),
        code_sha256=sha(Path(__file__)), bank_seed=cfg['bank_seed'],
        phase_episode_ids={key: values.tolist() for key, values in episode_ids.items()},
        episode_starts=data['starts'].tolist(), episode_ends=data['ends'].tolist(),
        phase_codes=PHASES, stream_codes=STREAMS,
        seed_order=['bank_seed', 'phase', 'shell', 'zero_based_slot', 'zero_based_attempt', 'stream'],
        case_id='1,000,000*phase + 10,000*shell + zero-based slot',
        ordering='Cells and global frame IDs sorted in raw row order; donor episodes sorted by raw episode ID',
        anchor_rule='Strict physical interior episode frame (first and terminal frame excluded)',
        goal_rule='Other episode and playable goal cell, all valid frame positions in selected shell and sector',
        cap=MAX_PROPOSALS, angle_sectors='Counterclockwise from positive X, left incl/right excl',
        region='Split playable grid bounding rectangle in thirds per grid coordinate, i_bin*3+j_bin',
        wall_grazing_m=GRAZE_TOL, reset_wall_penetration_m=WALL_PENETRATION, near_stationary_mps=STATIONARY_SPEED,
        reverse_velocity='Signed velocity projection <0 for a nonstationary start',
        historical_files=evidence['files'],
        statistics_rule={key: cfg[key] for key in ('primary_steps', 'readout_steps', 'thresholds', 'familywise_alpha',
                         'primary_range_claims', 'positive_looks_per_shell', 'confirm_cases_per_shell',
                         'borderline_total_cases', 'borderline_shells_per_checkpoint_and_start')},
    )
    spec_path = directory / 'prospective_spec.json'
    if spec_path.exists() and read(spec_path) != spec:
        raise ValueError('Task bank construction rules changed during a partial freeze')
    write(spec_path, spec)
    history_path = directory / 'historical_exclusions.json'
    write(history_path, evidence)
    spec_sha = sha(spec_path)
    use_local_diagnostics()
    env = _archive_env('antmaze')
    try:
        raw = env.unwrapped
        if (env.spec.id, raw._goal_tol, raw.dt, raw.model.nq, raw.model.nv) != (
            'antmaze-giant-v0', cfg['success_radius_m'], cfg['step_seconds'], 15, 14
        ):
            raise ValueError('Wrong Ant environment, timing, dimensions or goal tolerance')
        env.reset(seed=0)
        geometry = Geometry(env, data)
        paths = {}
        for phase, episodes in episode_ids.items():
            population = PhasePopulation(data, geometry, episodes)
            paths[phase] = [_bank_shell(directory, cfg, data, geometry, env, population, exclusions, phase,
                                        shell, spec_sha)
                            for shell in range(len(cfg['distance_edges_m']) - 1)]
        files = {path.name: sha(path) for path in (spec_path, history_path)}
        for shells in paths.values():
            for shell in shells:
                files.update(shell['files'])
                name = Path(shell['path']).with_suffix('.json').name
                files[name] = sha(directory / name)
        result = dict(at=stamp(), files=files, shells=paths, phase_episode_ids=spec['phase_episode_ids'],
                      geometry=dict(maze=geometry.graph.maze, grid_unit=geometry.graph.unit,
                                    offset=geometry.graph.offset, actual_validation_free_rows=int(geometry.free_rows.sum())),
                      statistics_rule=spec['statistics_rule'],
                      validation_sha256=cfg['validation_sha256'], source_sha256=sha(Path(__file__)),
                      native_environment=env.spec.id, control_dt_seconds=raw.dt, start_conditions=CONDITIONS,
                      physical_snapshot='Full mjSTATE_INTEGRATION, PCG64 state, task, goal, zero TimeLimit elapsed steps')
        write(manifest, result)
        return result
    finally:
        env.close()

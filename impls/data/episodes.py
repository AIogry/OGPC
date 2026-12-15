"""Episode boundaries in raw offline records."""
import numpy as np

STITCH_OBSERVATION_DIMS = {'point': 2, 'ant': 29, 'humanoid': 69}


def episode_layout(terminals):
    terminals = np.asarray(terminals, bool)
    ends = np.flatnonzero(terminals)
    if not len(ends) or ends[-1] != len(terminals) - 1:
        raise ValueError('Incomplete raw episodes')
    starts = np.r_[0, ends[:-1] + 1]
    episode = np.searchsorted(ends, np.arange(len(terminals)), side='left')
    return starts, ends, episode.astype(np.int32)


def load_stitch_observations(path, body):
    """Read full observations and inclusive episode boundaries from a Stitch archive."""
    with np.load(path, allow_pickle=False) as archive:
        observations = np.asarray(archive['observations'], dtype=np.float32)
        terminals = archive['terminals']
    if terminals.ndim != 1 or observations.shape != (len(terminals), STITCH_OBSERVATION_DIMS[body]):
        raise ValueError(f'Unexpected {body} observation or terminal shape: {path}')
    if not np.isfinite(observations).all() or not np.isin(terminals, (0, 1)).all():
        raise ValueError(f'Invalid observation or terminal values: {path}')
    starts, ends, _ = episode_layout(terminals)
    return observations, starts, ends


def sample_episodes(starts, ends, config):
    """Sample distinct episodes, preserving original row indices and each terminal frame."""
    eligible = np.flatnonzero(ends > starts)
    count = config['episodes']
    if len(eligible) < count:
        raise ValueError(f'Expected {count} episodes with transitions, found {len(eligible)}')
    rng = np.random.default_rng(config['seed'])
    chosen = sorted(rng.choice(eligible, size=count, replace=False))
    stride = config['frame_stride']
    return {int(episode): np.r_[np.arange(starts[episode], ends[episode], stride), ends[episode]]
            for episode in chosen}

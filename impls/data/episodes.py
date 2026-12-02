"""Episode boundaries in raw offline records."""
import numpy as np

def episode_layout(terminals):
    terminals = np.asarray(terminals, bool)
    ends = np.flatnonzero(terminals)
    if not len(ends) or ends[-1] != len(terminals) - 1:
        raise ValueError('Incomplete raw episodes')
    starts = np.r_[0, ends[:-1] + 1]
    episode = np.searchsorted(ends, np.arange(len(terminals)), side='left')
    return starts, ends, episode.astype(np.int32)

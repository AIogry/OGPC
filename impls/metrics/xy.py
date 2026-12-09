"""Euclidean distance between the first two observation coordinates, in metres."""
import numpy as np

UNIT = 'metres'


def distance(source, target):
    """Score aligned or broadcastable observation pairs using XY only."""
    return np.linalg.norm(source[..., :2] - target[..., :2], axis=-1)


def row_cost(observations):
    """Return the pairwise XY cost matrix for two groups of recorded rows."""
    def cost(source_rows, target_rows):
        return distance(observations[source_rows, None], observations[target_rows])

    return cost

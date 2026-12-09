"""Pairwise IQE costs for clustering with a frozen observation encoder."""
import numpy as np

UNIT = 'IQE score'


def symmetric_cost(left, right, alpha):
    delta = left[:, None] - right

    def reduce(positive):
        return (alpha * positive.max(axis=-1) + (1 - alpha) * positive.mean(axis=-1)).mean(axis=-1)

    return np.maximum(reduce(np.maximum(delta, 0)), reduce(np.maximum(-delta, 0)))


def row_cost(observations, rows, encode):
    """Encode the selected rows once, then score pairs of recorded row groups."""
    rows = np.sort(rows)
    batches = []
    for batch in np.array_split(rows, (len(rows) + 1023) // 1024):
        features, alpha = encode(observations[batch])
        batches.append(np.asarray(features))
    features = np.concatenate(batches)
    alpha = np.asarray(alpha)

    def cost(source_rows, target_rows):
        left, right = np.searchsorted(rows, source_rows), np.searchsorted(rows, target_rows)
        return symmetric_cost(features[left], features[right], alpha)

    return cost

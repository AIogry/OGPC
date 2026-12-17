"""Metric-only neighborhoods, trajectory lookahead, and offline policy operators."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata


def lookahead(arc, distance, *, clamp=False):
    """Select the first strictly later frame whose cumulative directed arc reaches distance."""
    arc = np.asarray(arc, np.float64)
    if not len(arc) or distance <= 0 or np.any(np.diff(arc) < 0):
        raise ValueError('Expected a nonempty monotone arc and a positive scale')
    indices = np.maximum(np.searchsorted(arc, arc + distance), np.arange(len(arc)) + 1)
    return np.minimum(indices, len(arc) - 1) if clamp else np.where(indices < len(arc), indices, -1)


def action_residual(left, right):
    return np.mean(np.square(np.subtract(left, right, dtype=np.float64)), axis=-1)


def project(metric, state, backbone):
    cost = np.maximum(*metric.query_costs(state, backbone))
    best = int(cost.argmin())
    return best, float(cost[best])


class PivotRadius:
    """Exact max-symmetrized IQE radius via directed triangle lower bounds."""

    def __init__(self, metric, features, rows, projections):
        self.metric = metric
        self.features = features
        self.rows = np.asarray(rows)
        self.tree = cKDTree(projections)
        if len(self.rows) != len(projections):
            raise ValueError('Reference feature and pivot projection counts differ')
        magnitude = max(1., np.max(np.abs(projections)))
        self.margin = 128 * np.finfo(np.float64).eps * metric.width * magnitude

    def query(self, feature, epsilon):
        forward, reverse = self.metric.query_costs(feature, self.metric.pivots)
        point = np.column_stack((forward, reverse)).ravel()
        margin = max(self.margin, 128 * np.finfo(np.float64).eps * self.metric.width
                     * max(1., np.max(np.abs(point))))
        candidates = np.asarray(self.tree.query_ball_point(point, epsilon + margin, p=np.inf), dtype=np.int64)
        candidates.sort()
        if not len(candidates):
            return self.rows[:0], 0
        cost = np.maximum(*self.metric.query_costs(feature, self.features[self.rows[candidates]]))
        return self.rows[candidates[cost <= epsilon]], len(candidates)


@dataclass(frozen=True)
class Operator:
    progress: float
    mean_K_pi: float
    top_K_pi: float
    neighbors: int


def empirical(progress, residual, bandwidth):
    """Return weighted progress and kernel alignment averaged over the neighborhood."""
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError('Kernel bandwidth must be finite and positive')
    if not len(progress):
        return Operator(np.nan, 0., 0., 0)
    weights = np.exp(-residual / bandwidth)
    mass = float(weights.sum())
    return Operator(float(weights @ progress / (mass + 1e-8)), float(weights.mean()),
                    float(weights.max()), len(weights))


def decision(progress, mean_K_pi, neighbors, gamma, minimum):
    """Continuous rank margin and the exact joint acceptance predicate."""
    progress = np.asarray(progress, np.float64)
    mean_K_pi = np.asarray(mean_K_pi, np.float64)
    valid = (np.asarray(neighbors) >= 1) & np.isfinite(progress)
    progress_margin = (progress - gamma) / max(abs(gamma), np.finfo(float).eps)
    log_alignment = np.full(mean_K_pi.shape, -np.inf)
    np.log(mean_K_pi, out=log_alignment, where=mean_K_pi > 0)
    score = np.minimum(progress_margin, log_alignment - np.log(minimum))
    return np.where(valid, score, -np.inf), valid & (progress > gamma) & (mean_K_pi >= minimum)


def subsumption(switch_score, switch_keep, self_prog, gamma):
    """Add the query's realized forward flow to the switching predicate and margin."""
    margin = (self_prog - gamma) / max(abs(gamma), np.finfo(float).eps)
    return np.minimum(switch_score, margin), switch_keep & (self_prog > gamma)


def auroc(labels, scores):
    labels = np.asarray(labels, bool)
    positive = int(labels.sum())
    negative = len(labels) - positive
    if not positive or not negative:
        return None
    rank = rankdata(scores)
    return float((rank[labels].sum() - positive * (positive + 1) / 2) / (positive * negative))


def strict_wall_recall(parallel, wall, scores, eligible):
    """Floor rejection is enforced regardless of the observed cross-wall scores."""
    wall_eligible = wall & eligible
    cutoff = np.max(scores[wall_eligible], initial=-np.inf)
    kept = eligible & (scores > cutoff)
    return int((kept & parallel).sum()), int(parallel.sum()), float(cutoff)


def top_mask(scores, count):
    """Choose the count-matched ranking baseline with input-order tie breaking."""
    result = np.zeros(len(scores), bool)
    result[np.argsort(-scores, kind='stable')[:count]] = True
    return result


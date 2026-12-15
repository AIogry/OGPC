"""Paired distance, detour slack, discrimination and triangle diagnostics."""
import numpy as np
from scipy.stats import rankdata


EPSILON = 1e-6


def segment_metrics(score, start, end, strides, far_offset=None):
    delta = float(score(start, end))
    out = {'delta': delta}
    for stride in strides:
        rows = np.r_[np.arange(start, end, stride), end]
        length = float(score(rows[:-1], rows[1:]).sum())
        out.update({f'length_k{stride}': length, f'eta_k{stride}': delta / (length + EPSILON)})
    middle = np.arange(start + 1, end)
    slack = score(start, middle) + score(middle, end) - delta
    argmax = int(slack.argmax())
    out.update(max_slack=float(slack[argmax]), normalized_slack=float(slack[argmax] / (delta + EPSILON)))
    if far_offset is not None:
        out.update(frame_error=abs(int(middle[argmax]) - (start + far_offset)), max_slack_row=int(middle[argmax]))
    return out


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def quantiles(data, probabilities=(.10, .50, .90)):
    finite = [value for value in data if value is not None]
    return [float(value) for value in np.quantile(finite, probabilities)] if finite else [None] * len(probabilities)


def distribution(records):
    records = list(records)
    keys = sorted({key for record in records for key in record} - {'max_slack_row'})
    return {key: dict(n=sum(record.get(key) is not None for record in records),
                      quantiles=quantiles(record.get(key) for record in records))
            for key in keys}


def auroc(positive, negative):
    """Tie-aware Mann–Whitney area for scores oriented toward the positive class."""
    if not len(positive) or not len(negative):
        return None
    ranks = rankdata(np.r_[positive, negative], method='average')
    n = len(positive)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(negative)))


def auc_table(segments, metric, strides):
    efficiencies = [f'eta_k{stride}' for stride in strides]
    comparisons = {
        'move_vs_dwell': (segments['straight'] + segments['obstacle_turn'], segments['dwell_jitter'],
                          {'delta': 1, **dict.fromkeys(efficiencies, 1)}),
        'turn_vs_backtrack': (segments['obstacle_turn'], segments['backtrack'],
                              {**dict.fromkeys(efficiencies, 1), 'normalized_slack': -1}),
    }
    return {name: dict(positive=len(pos), negative=len(neg), scores={
        key: dict(direction='higher' if sign > 0 else 'lower',
                  auroc=auroc([sign * item['metrics'][metric][key] for item in pos],
                              [sign * item['metrics'][metric][key] for item in neg]))
        for key, sign in orientations.items()})
        for name, (pos, neg, orientations) in comparisons.items()}


def triangle_metrics(score, triplets):
    u, v, w = triplets.T
    uw, uv, vw = score(u, w), score(u, v), score(v, w)
    violation = np.maximum(0, uw - uv - vw)
    result = dict(n=len(triplets), quantiles=quantiles(violation, (.50, .95, .99)),
                  max=float(violation.max()), nonzero=int((violation > 0).sum()),
                  above_1e_6=int((violation > EPSILON).sum()))
    return result, np.column_stack((uw, uv, vw, violation))

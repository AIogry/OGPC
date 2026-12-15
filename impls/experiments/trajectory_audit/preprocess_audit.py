"""Extract trajectory spans using only aligned within-episode distance queries."""
from dataclasses import dataclass

import numpy as np


EPS = 1e-6
CATEGORIES = ('high_quality', 'inter_segment_bridge', 'head_dwell', 'tail_dwell',
              'all_low_quality_episode')
HIGH, BRIDGE, HEAD, TAIL, ALL_LOW = range(len(CATEGORIES))


@dataclass(frozen=True)
class Thresholds:
    d_stay: float
    eta_stay: float
    tau_norm: float
    d_min: float
    eta_min: float


def active_spans(frames, distance, arc, window, thresholds):
    """Return inclusive runs of frames covered by at least one passing window."""
    if frames <= window:
        return []
    starts = np.arange(frames - window)
    stops = starts + window
    net = distance(starts, stops)
    length = arc[stops] - arc[starts]
    passing = (net >= thresholds.d_stay) & (net / (length + EPS) >= thresholds.eta_stay)
    # Starts and stops are separately unique, even for overlapping windows.
    changes = np.zeros(frames + 1, dtype=np.int32)
    changes[starts[passing]] += 1
    changes[stops[passing] + 1] -= 1
    active = changes.cumsum()[:-1] > 0
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    return zip(edges[::2], edges[1::2] - 1)


def high_quality_spans(spans, distance, arc, min_sub_len, thresholds):
    """Split at the earliest maximum-slack interior frame, keeping chronological order."""
    for start, stop in spans:
        stack = [(int(start), int(stop))]
        while stack:
            first, last = stack.pop()
            steps = last - first
            if steps == 0:
                continue
            net = float(distance(first, last))
            normalized = 0.0
            if steps > 1:
                mids = np.arange(first + 1, last)
                slack = distance(first, mids) + distance(mids, last) - net
                peak = int(slack.argmax())
                normalized = slack[peak] / (net + EPS)
                if normalized > thresholds.tau_norm and steps >= 2 * min_sub_len:
                    split = first + 1 + peak
                    stack.extend(((split, last), (first, split)))
                    continue
            length = arc[last] - arc[first]
            if (net >= thresholds.d_min and net / (length + EPS) >= thresholds.eta_min
                    and normalized <= thresholds.tau_norm):
                yield first, last


def partition(frames, distance, window, min_sub_len, thresholds):
    """Partition transitions [first, last) into labeled intervals with inclusive frame ends."""
    if frames < 1 or window < 1 or min_sub_len < 1:
        raise ValueError('Expected positive frame count, window and minimum split length')
    rows = np.arange(frames)
    arc = np.r_[0.0, np.cumsum(distance(rows[:-1], rows[1:]), dtype=np.float64)]
    active = active_spans(frames, distance, arc, window, thresholds)
    high = list(high_quality_spans(active, distance, arc, min_sub_len, thresholds))
    if not high:
        return [(0, frames - 1, ALL_LOW)]

    result = []
    previous = 0
    for first, last in high:
        if first > previous:
            result.append((previous, first, HEAD if not result else BRIDGE))
        result.append((first, last, HIGH))
        previous = last
    if previous < frames - 1:
        result.append((previous, frames - 1, TAIL))
    return result

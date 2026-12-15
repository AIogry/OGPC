"""Official maze labels and diagnostics used for query selection and evaluation."""
import numpy as np

from .pileup import auroc, quantiles

CELL_TYPES = ('t_junction', 'l_corner', 'straight_corridor', 'other_open', 'wall_or_outside')
COMPARISONS = ((0, 2), (0, 1), (1, 2))


def cell_labels(grid, points):
    kinds = np.full(grid.cells.shape, 4, dtype=np.int8)
    three = np.zeros_like(kinds, dtype=bool)
    for cell in grid.open:
        neighbors = grid.neighbors(cell)
        three[cell] = len(neighbors) == 3
        if len(neighbors) >= 3:
            kinds[cell] = 0
        elif len(neighbors) == 2:
            directions = np.asarray(neighbors) - cell
            kinds[cell] = 1 if directions[0] @ directions[1] == 0 else 2
        else:
            kinds[cell] = 3
    cells = grid.cells_of(points)
    inside = ((cells >= 0) & (cells < grid.cells.shape)).all(axis=1)
    indices = tuple(cells[inside].T)
    labels, t3 = np.full(len(cells), 4, dtype=np.int8), np.zeros(len(cells), dtype=bool)
    labels[inside], t3[inside] = kinds[indices], three[indices]
    return labels, t3


def select_queries(offsets, three_way, min_frames, count, seed):
    eligible = np.flatnonzero((np.diff(offsets) >= min_frames) &
                              (np.add.reduceat(three_way, offsets[:-1]) > 0))
    if len(eligible) < count:
        raise ValueError(f'Only {len(eligible)} eligible T-junction segments, need {count}')
    ids = np.random.default_rng(seed).choice(eligible, count, replace=False)
    return ids, len(eligible)


def summarize(eps, results):
    labels = np.concatenate([r['labels'][:r['support'].shape[1]] for r in results])
    support = np.concatenate([r['support'] for r in results], axis=1)
    jaccard = np.concatenate([r['jaccard'] for r in results], axis=1)
    empty = np.concatenate([r['empty'] for r in results], axis=1)
    chords = np.sum([r['chords'] for r in results], axis=0).cumsum(axis=0)
    rows = []
    for i, value in enumerate(eps):
        valid = np.isfinite(jaccard[i])
        kinds, samples = {}, []
        for code, name in enumerate(CELL_TYPES):
            cell = labels == code
            scored = valid & cell
            samples.append(jaccard[i, scored])
            kinds[name] = dict(support_frames=cell.sum(), jaccard_frames=scored.sum(),
                               support_p10_p50_p90=quantiles(support[i, cell]),
                               jaccard_p10_p50_p90=quantiles(samples[-1]),
                               empty_unions=(empty[i] & scored).sum())
        open_pairs, interior_wall, corner, invalid = map(int, chords[i])
        pairs = int(chords[i].sum())
        walls = interior_wall + invalid
        lengths = [r['intervals'][i][:, 2] - r['intervals'][i][:, 1] + 1 for r in results]
        rows.append(dict(
            eps=value, cells=kinds, jaccard_frames=valid.sum(), empty_unions=empty[i].sum(),
            auroc={f'{CELL_TYPES[a]}_vs_{CELL_TYPES[b]}': auroc(samples[a], samples[b])
                   for a, b in COMPARISONS},
            leak=dict(pairs=pairs, walls=walls, percent=100 * walls / pairs if pairs else None,
                      wall_with_open_endpoints=interior_wall, invalid_endpoint_pairs=invalid,
                      corner_only_pairs=corner, open_pairs=open_pairs),
            intervals=dict(count=sum(map(len, lengths)), frames=quantiles(np.concatenate(lengths)),
                           query_fraction=quantiles(np.concatenate(
                               [length / len(r['labels']) for length, r in zip(lengths, results)])))))
    return rows


def sample_profiles(rows, results):
    valid = [i for i, row in enumerate(rows) if row['leak']['percent'] is not None]
    if not valid:
        return None, []
    level = min(valid, key=lambda i: (rows[i]['leak']['percent'], rows[i]['eps']))
    # Within the seeded query order, prefer profiles that show all three cell types.
    selected = sorted(results, key=lambda r: -len(set(r['labels']) & {0, 1, 2}))[:3]
    samples = []
    for r in selected:
        labels, cells = r['labels'], r['cells']
        support, jaccard = r['support'][level], r['jaccard'][level]
        # Preserve distinct consecutive cells even when their topology type agrees.
        cuts = np.flatnonzero(np.any(cells[1:] != cells[:-1], axis=1)) + 1
        regions = []
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(labels)]):
            valid_j = np.flatnonzero(np.isfinite(jaccard[a:b])) + a
            dip = int(valid_j[np.argmin(jaccard[valid_j])]) if len(valid_j) else None
            local_support = support[a:b]
            regions.append(dict(first=a, last=b - 1, cell=cells[a], type=CELL_TYPES[labels[a]],
                                support_min_med_max=[local_support.min(), np.median(local_support),
                                                     local_support.max()] if len(local_support) else None,
                                min_jaccard=jaccard[dip] if dip is not None else None,
                                dip_frame=dip, support_at_dip=support[dip] if dip is not None else None,
                                empty_union_at_dip=r['empty'][level, dip] if dip is not None else None))
        samples.append(dict(segment_id=r['id'], record=r['record'], frames=len(labels), cells=regions))
    return rows[level]['eps'], samples

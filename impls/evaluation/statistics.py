"""Paired success statistics and tabular output."""
import csv
from pathlib import Path
import numpy as np

def score(flags):
    x=np.asarray(flags)
    return dict(successes=int(x.sum()),episodes=x.size,percent=float(x.mean()*100.))


def paired(left,right,draws):
    # Equal episode count in every seed × task stratum in this protocol.
    delta=left.astype(np.int8)-right.astype(np.int8)
    samples=np.zeros(draws.shape[2])
    for i in range(delta.shape[0]):
        for t in range(delta.shape[1]):
            samples+=np.mean(delta[i,t][draws[i,t]],axis=1)
    samples*=100./(delta.shape[0]*delta.shape[1])
    return dict(delta_pp=float(delta.mean()*100),ci95_pp=np.quantile(samples,[.025,.975]),
                rescued=int((delta>0).sum()),harmed=int((delta<0).sum()))


def write_csv(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as stream:
        fields=list(dict.fromkeys(key for row in rows for key in row))
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def task_draws(evaluation, cfg, *, stream=0):
    """Draw directed pairs jointly across model seeds, or episodes independently within an official task."""
    rng=np.random.default_rng(np.random.SeedSequence([cfg['bootstrap_seed'],stream]))
    n=cfg.get('bootstrap_replicates',10000)
    if evaluation.bank!='official':
        return rng.integers(0,len(evaluation.rows),size=(n,len(evaluation.rows)),dtype=np.int32)
    task_ids=np.array([row['task'] for row in evaluation.rows])
    resampled=[]
    for task in sorted(set(task_ids)):
        indices=np.flatnonzero(task_ids==task)
        resampled.append(indices[rng.integers(len(indices),size=(n,len(indices)),dtype=np.int32)])
    return np.concatenate(resampled,axis=1)


def ci(values):
    return np.quantile(values,[.025,.975]).tolist()


def boot_means(values,draws):
    # An outcome for each directed pair averages its three fixed model seeds first.
    pair_means=np.mean(np.atleast_2d(values),axis=0)
    return pair_means[draws].mean(axis=1)


def x100_interval(vals):
    return f"[{vals[0]:.1f}, {vals[1]:.1f}]"


def pair_rates(left, right, *, names=('stitch', 'navigate')):
    a, b = names
    dif = left.astype(np.int8)-right.astype(np.int8)
    return dict(episodes=left.size, **{f'{a}_successes': int(left.sum()), f'{b}_successes': int(right.sum()),
                f'{a}_percent': float(left.mean()*100), f'{b}_percent': float(right.mean()*100)},
                delta_pp=float(dif.mean()*100), rescued=int((dif > 0).sum()), harmed=int((dif < 0).sum()),
                both_success=int((left & right).sum()), both_failure=int((~left & ~right).sum()))


def pair_intervals(left, right, draws, *, names=('stitch', 'navigate')):
    a, b = boot_means(left, draws)*100, boot_means(right, draws)*100
    difference = a-b
    sa, sb, diff = ci(a), ci(b), ci(difference)
    a_name, b_name = names
    return {f'{a_name}_ci_lo': sa[0], f'{a_name}_ci_hi': sa[1],
            f'{b_name}_ci_lo': sb[0], f'{b_name}_ci_hi': sb[1],
            'ci_lo_pp': diff[0], 'ci_hi_pp': diff[1]}, (a, b, difference)


def audit_pair_table(row, left, right, draws, *, names=('stitch', 'navigate')):
    """Reduce raw-hit flags separately and verify the paired means and percentile bounds."""
    checked = {}
    for a, b in zip(left, right):
        label = (int(a), int(b))
        checked[label] = checked.get(label, 0)+1
    counts = (sum(checked.values()), checked.get((1, 1), 0), checked.get((0, 0), 0),
              checked.get((1, 0), 0), checked.get((0, 1), 0))
    total, both_success, both_failure, rescued, harmed = counts
    a, b = names
    if (counts != tuple(row[k] for k in ('episodes', 'both_success', 'both_failure', 'rescued', 'harmed')) or
            (row[f'{a}_successes'], row[f'{b}_successes']) != (both_success+rescued, both_success+harmed) or
            not np.isclose(row['delta_pp'], 100*(rescued-harmed)/total, atol=1e-12)):
        raise ValueError(f'Separate raw-outcome counts differ for {row}')
    draw_left = np.count_nonzero(left[draws], axis=1)
    draw_right = np.count_nonzero(right[draws], axis=1)
    for draws_stat, bounds in ((draw_left, (f'{a}_ci_lo', f'{a}_ci_hi')),
                               (draw_right, (f'{b}_ci_lo', f'{b}_ci_hi')),
                               (draw_left-draw_right, ('ci_lo_pp', 'ci_hi_pp'))):
        samples = np.sort(draws_stat)*100/total
        positions = (samples.size-1)*np.array([.025, .975])
        independently_interpolated = np.interp(positions, np.arange(samples.size), samples)
        if not np.allclose(independently_interpolated, [row[k] for k in bounds], atol=1e-10, rtol=0):
            raise ValueError(f'Separate resampling percentiles differ for {row}')

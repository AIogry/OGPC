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

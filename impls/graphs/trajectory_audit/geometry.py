"""Exact cell traversal and arc-length geometry for logged trajectory audits."""
import ast
from pathlib import Path
import numpy as np

EPS = 1e-9


class Grid:
    def __init__(self, cells, unit=4., offset=(4., 4.)):
        self.cells = np.asarray(cells, dtype=np.int8)
        self.unit = float(unit)
        self.offset = np.asarray(offset, dtype=float)
        self.open = [tuple(map(int, p)) for p in np.argwhere(self.cells == 0)]
        self.sections = [(a, b) for a in self.open for b in self.neighbors(a)]
        self.section_index = {edge: i for i, edge in enumerate(self.sections)}

    @classmethod
    def from_source(cls, path):
        tree = ast.parse(Path(path).read_text())
        maps = []
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
                if any(isinstance(x, ast.Constant) and x.value == 'giant' for x in node.test.comparators):
                    for statement in node.body:
                        if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'maze_map' for t in statement.targets):
                            maps.append(ast.literal_eval(statement.value))
        if len(maps) != 1:
            raise ValueError('Expected one literal Giant map in registered source')
        return cls(maps[0])

    def cell(self, xy):
        return tuple(np.floor((np.asarray(xy)+self.offset+self.unit/2)/self.unit).astype(int)[::-1])

    def cells_of(self,xy):
        return np.floor((np.asarray(xy)+self.offset+self.unit/2)/self.unit).astype(int)[:,::-1]

    def center(self, cell):
        return np.asarray(cell[::-1], dtype=float)*self.unit-self.offset

    def valid(self, cell):
        i, j = cell
        return 0 <= i < self.cells.shape[0] and 0 <= j < self.cells.shape[1] and self.cells[i, j] == 0

    def neighbors(self, cell):
        i, j = cell
        return sorted(p for p in [(i-1,j),(i,j-1),(i,j+1),(i+1,j)] if self.valid(p))

    def junction(self, cell):
        neighbors = self.neighbors(cell)
        return len(neighbors) >= 3 or (len(neighbors) == 2 and
                np.dot(np.subtract(neighbors[0], cell), np.subtract(neighbors[1], cell)) == 0)

    def traverse(self, p, q):
        """Return positive-length cell intervals, rejecting walls and corner-only jumps."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        if not np.isfinite([p,q]).all():
            return [], 'nonfinite'
        if not self.valid(self.cell(p)) or not self.valid(self.cell(q)):
            return [], 'wall'
        if self.cell(p)==self.cell(q):
            return [(self.cell(p),0.,1.)],None
        delta = q-p
        cuts = [0., 1.]
        for axis in range(2):
            if abs(delta[axis]) <= 1e-14:
                continue
            lo, hi = sorted((p[axis], q[axis]))
            a = int(np.floor((lo+self.offset[axis]+self.unit/2)/self.unit))
            b = int(np.ceil((hi+self.offset[axis]+self.unit/2)/self.unit))
            for k in range(a, b+1):
                t = (k*self.unit-self.offset[axis]-self.unit/2-p[axis])/delta[axis]
                if 0 < t < 1:
                    cuts.append(float(t))
        cuts = sorted(set(cuts))
        intervals = [(self.cell(p+((a+b)/2)*delta), a, b) for a,b in zip(cuts,cuts[1:]) if b-a > 1e-14]
        if any(not self.valid(c) for c,_,_ in intervals):
            return [], 'wall'
        if any(sum(abs(x-y) for x,y in zip(a[0],b[0])) > 1 for a,b in zip(intervals,intervals[1:])):
            return [], 'corner'
        return intervals, None

    def clear(self, p, q):
        return self.traverse(p, q)[1] is None

    def pair_reasons(self,p,q):
        """Vectorized convex-cell acceptance; other pairs use exact grid traversal."""
        p,q=np.asarray(p,float),np.asarray(q,float)
        finite=np.isfinite(p).all(1)&np.isfinite(q).all(1)
        a=np.floor((np.where(np.isfinite(p),p,0)+self.offset+self.unit/2)/self.unit).astype(int)[:,::-1]
        b=np.floor((np.where(np.isfinite(q),q,0)+self.offset+self.unit/2)/self.unit).astype(int)[:,::-1]
        def valid(c):
            inside=(c>=0).all(1)&(c<np.asarray(self.cells.shape)).all(1)
            clipped=np.clip(c,[0,0],np.asarray(self.cells.shape)-1)
            return inside&(self.cells[clipped[:,0],clipped[:,1]]==0)
        both=valid(a)&valid(b)&finite
        difference=b-a
        same=(np.abs(difference).sum(1)<=1)&both
        reasons=np.full(len(p),'wall',dtype=object);reasons[~finite]='nonfinite';reasons[same]=None
        diagonal=both&(np.abs(difference)==1).all(1)&(np.abs(q-p)>1e-14).all(1)
        ids=np.flatnonzero(diagonal)
        handled=np.zeros(len(p),bool)
        if len(ids):
            boundary=(a[ids,::-1]+(difference[ids,::-1]>0))*self.unit-self.offset-self.unit/2
            times=(boundary-p[ids])/(q[ids]-p[ids])
            regular=(times>1e-14).all(1)&(times<1-1e-14).all(1)
            ids=ids[regular];times=times[regular]
            corner=np.abs(times[:,0]-times[:,1])<=1e-14
            middle=a[ids].copy();x_first=times[:,0]<times[:,1]
            middle[:,1]+=np.where(x_first,difference[ids,1],0)
            middle[:,0]+=np.where(x_first,0,difference[ids,0])
            reasons[ids]=np.where(valid(middle),None,'wall');reasons[ids[corner]]='corner';handled[ids]=True
        for i in np.flatnonzero(both&~same&~handled):reasons[i]=self.traverse(p[i],q[i])[1]
        return reasons


def arc(xy):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(np.asarray(xy,float),axis=0),axis=1))]


def clip_rectangle(p,q,lower,upper):
    enter,leave=0.,1.
    for a,b,lo,hi in zip(p,q,lower,upper):
        if abs(b-a)<=1e-14:
            if a<lo or a>hi:return None
        else:
            x,y=sorted(((lo-a)/(b-a),(hi-a)/(b-a)))
            enter=max(enter,x);leave=min(leave,y)
    return (enter,leave) if enter<=leave else None


def interpolate(xy, distance, values):
    distance, unique = np.unique(distance, return_index=True)
    xy = np.asarray(xy)[unique]
    return np.column_stack([np.interp(values, distance, xy[:,i]) for i in range(xy.shape[1])])


def resample(xy, spacing=.05):
    distance = arc(xy)
    values = np.unique(np.r_[np.arange(0, distance[-1], spacing), distance[-1]])
    return interpolate(xy, distance, values), values


def directions(xy, distances, positions, halfwidth=.2):
    before = interpolate(xy, distances, np.maximum(0,np.asarray(positions)-halfwidth))
    after = interpolate(xy, distances, np.minimum(distances[-1],np.asarray(positions)+halfwidth))
    delta = after-before
    norm = np.linalg.norm(delta,axis=1)
    return np.divide(delta,norm[:,None],out=np.full_like(delta,np.nan),where=norm[:,None]>EPS)


def angle(a, b):
    if not np.isfinite([a,b]).all():
        return float('nan')
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b),-1,1))))


def events(xy, start, grid):
    """Keep same-step crossings; reset continuity at invalid raw transitions."""
    result, quality = [], []
    segment = 0
    previous = None
    for local in range(len(xy)-1):
        p,q = np.asarray(xy[local],float),np.asarray(xy[local+1],float)
        if np.isfinite([p,q]).all() and np.linalg.norm(q-p) <= 1e-14:
            continue
        if np.isfinite([p,q]).all() and grid.cell(p)==grid.cell(q) and grid.valid(grid.cell(p)):
            intervals,reason=[(grid.cell(p),0.,1.)],None
        else:
            intervals, reason = grid.traverse(p,q)
        if reason:
            quality.append(dict(row0=start+local,row1=start+local+1,reason=reason))
            segment += 1
            previous = None
            continue
        for cell, t0, t1 in intervals:
            if previous is not None and previous != cell:
                if (previous,cell) not in grid.section_index:
                    quality.append(dict(row0=start+local,row1=start+local+1,reason='corner'))
                    segment += 1
                else:
                    result.append(dict(section=grid.section_index[previous,cell],segment=segment,
                        row0=start+local,row1=start+local+1,alpha=float(t0),step=start+local+1,
                        xy=(p+t0*(q-p)).tolist()))
            previous = cell
    return result, quality


def frechet(a, b, grid):
    """Discrete monotone minimax alignment with map-filtered pair cells."""
    previous = np.full(len(b), np.inf)
    for i,p in enumerate(a):
        current = np.full(len(b), np.inf)
        for j,q in enumerate(b):
            if not grid.clear(p,q):
                continue
            predecessor = 0. if i == j == 0 else min(
                previous[j], current[j-1] if j else np.inf, previous[j-1] if j else np.inf)
            current[j] = max(predecessor, float(np.linalg.norm(p-q)))
        previous = current
    return float(previous[-1])


def complete_link_groups(ids, qualified):
    groups = []
    for episode in sorted(ids):
        for group in groups:
            if all(tuple(sorted((episode,other))) in qualified for other in group):
                group.append(episode)
                break
        else:
            groups.append([episode])
    return groups

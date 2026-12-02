"""Raw episode indices, four independent sampling streams and witnessed pools."""
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import numpy as np
from impls.legacy.utils.goal_spec import GoalSpec, StateTransform, reached


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def reverse_distances(nodes):
    adj = defaultdict(set)
    for a, b in zip(nodes[:-1], nodes[1:]):
        adj[int(b)].add(int(a))
    distances = {int(nodes[-1]): 0}
    queue = deque([int(nodes[-1])])
    while queue:
        x = queue.popleft()
        for y in adj[x]:
            if y not in distances:
                distances[y] = distances[x] + 1
                queue.append(y)
    return distances


class RawData:
    def __init__(self, path, split_seed=20261110, expected_hash=None):
        self.path = str(Path(path).resolve())
        self.sha = sha256(path)
        if expected_hash and self.sha != expected_hash:
            raise ValueError('Raw dataset checksum mismatch.')
        with np.load(path, allow_pickle=False) as z:
            self.obs = z['observations'].astype(np.float32)
            self.actions = z['actions'].astype(np.float32)
            self.ends = np.flatnonzero(z['terminals']).astype(np.int32)
            if not np.array_equal(self.obs, np.concatenate([z['qpos'], z['qvel']], axis=1)):
                raise ValueError('Observation does not match qpos/qvel.')
        if self.obs.shape[1] != 29 or self.actions.shape[1] != 8 or self.ends[-1] != len(self.obs)-1:
            raise ValueError('Expected complete Ant raw episodes.')
        self.starts = np.r_[0, self.ends[:-1]+1].astype(np.int32)
        self.frame_episode = np.repeat(np.arange(len(self.ends)), self.ends-self.starts+1)
        permutation = np.random.default_rng(split_seed).permutation(len(self.ends))
        if len(permutation) != 500:
            raise ValueError('This registered pilot expects the 500-episode TRAIN file.')
        self.split = {'seed': split_seed, 'rng': 'numpy.default_rng/PCG64',
                      'fit': sorted(map(int, permutation[:450])),
                      'calibration_select': sorted(map(int, permutation[450:475])),
                      'calibration_audit': sorted(map(int, permutation[475:]))}
        self.fit_mask = np.isin(self.frame_episode, self.split['fit'])
        valid = self.fit_mask.copy(); valid[self.ends] = False
        self.valid_fit = np.flatnonzero(valid)
        self.fit_frames = np.flatnonzero(self.fit_mask)
        self.transform = StateTransform.fit(self.obs[self.fit_mask])
        self.normalized = self.transform.encode(self.obs)
        xycell = np.floor((self.obs[:, :2]+6)/4).astype(np.int32)
        self.ncols = int(xycell[self.fit_mask, 0].max())+2
        self.cells = xycell[:, 1]*self.ncols+xycell[:, 0]
        self.core = np.max(np.abs(self.obs[:, :2]-(-4+4*xycell)), axis=1) <= 1.6
        self.visit = np.full(len(self.obs), -1, np.int32)
        adjacency = defaultdict(set)
        for ep in self.split['fit']:
            lo, hi = self.starts[ep], self.ends[ep]
            hits = np.flatnonzero(self.core[lo:hi+1])+lo
            if not len(hits):
                continue
            c = self.cells[hits]; boundaries = np.flatnonzero(np.r_[True, np.diff(c)!=0])
            nodes, times = c[boundaries], hits[boundaries]
            self.visit[lo:hi+1] = ep*10000 + np.maximum(0, np.searchsorted(times, np.arange(lo,hi+1), side='right')-1)
            for x, y in zip(nodes[:-1], nodes[1:]):
                if self.adjacent(x, y): adjacency[int(x)].add(int(y))
        self.adjacency = dict(adjacency)
        free = set(map(int, self.cells[self.fit_mask]))
        self.distances = {}
        for s in free:
            dist = {s:0}; queue = deque([s])
            while queue:
                x = queue.popleft()
                for y in adjacency[x]:
                    if y not in dist: dist[y]=dist[x]+1; queue.append(y)
            self.distances[s] = dist

    def adjacent(self, a, b):
        return abs(int(a)//self.ncols-int(b)//self.ncols)+abs(int(a)%self.ncols-int(b)%self.ncols)==1

    def first_hit(self, start, goal, spec=GoalSpec()):
        if goal < start or self.frame_episode[start] != self.frame_episode[goal]:
            raise ValueError('First-hit query crosses an episode.')
        hit = np.flatnonzero(reached(self.obs[start:goal+1], self.obs[goal], spec))
        if not len(hit): raise ValueError('A real goal must witness its own arrival.')
        return int(start+hit[0])

    def walk(self, start, end):
        nodes, times = [int(self.cells[start])], [int(start)]
        for t in np.flatnonzero(self.core[start:end+1])+start:
            node = int(self.cells[t])
            if node != nodes[-1]: nodes.append(node); times.append(int(t))
        if int(self.cells[end]) != nodes[-1]:
            nodes.append(int(self.cells[end])); times.append(int(end))
        elif len(nodes)>1:
            times[-1] = int(end)
        return nodes, times

    def extract(self, start, goal, max_steps=50):
        """Return raw-index tuples (source, witness, goal, target, kind, band)."""
        q = self.first_hit(start, goal)
        if q == start: return []
        nodes, times = self.walk(start, q)
        if any(not self.adjacent(a,b) for a,b in zip(nodes[:-1],nodes[1:])):
            return []
        dist = reverse_distances(nodes)
        labels = []
        for i in range(len(nodes)-1):
            j=i
            while j+1<len(nodes) and times[j+1]-times[i]<=max_steps and dist[nodes[j+1]]==dist[nodes[j]]-1:
                j+=1
            if j==i: continue
            s,w=times[i],times[j]
            terminal=bool(reached(self.obs[w],self.obs[goal]))
            d=self.distances[int(self.cells[s])].get(int(self.cells[goal]),-1)
            if terminal:
                labels.append((s,w,goal,goal,1,-1))  # terminal belongs to adjust only
            elif d>0:
                labels.append((s,w,goal,w,0,0 if d<10 else (1 if d<20 else 2)))
        # Full-state completion is meaningful even with identical XY/cell.
        candidates=np.arange(max(start,q-max_steps),q)
        candidates=candidates[self.cells[candidates]==self.cells[q]]
        if len(candidates):
            b=int(candidates[0])
            if not reached(self.obs[b],self.obs[goal]): labels.append((b,q,goal,goal,1,-1))
        return labels


class LabelPool:
    def __init__(self, rows, data):
        self.rows=np.asarray(rows,np.int32).reshape(-1,6)
        if not len(self.rows): raise ValueError('Empty high-actor label pool.')
        self.banks={}
        for kind,band in [(0,0),(0,1),(0,2),(1,-1)]:
            ids=np.flatnonzero((self.rows[:,4]==kind)&(self.rows[:,5]==band))
            by_episode=defaultdict(lambda:defaultdict(list))
            for row in ids:
                src=int(self.rows[row,0]);ep=int(data.frame_episode[src]);visit=int(data.visit[src])
                by_episode[ep][visit].append(int(row))
            self.banks[kind,band]={e:{v:np.asarray(rr,np.int32) for v,rr in visits.items()} for e,visits in by_episode.items()}
            if not by_episode: raise ValueError(f'No real labels for required pool stratum {(kind,band)}.')
        self.summary={f'{kind}:{band}':{'labels':int(np.sum((self.rows[:,4]==kind)&(self.rows[:,5]==band))),
                       'episodes':len(bank),'visits':sum(map(len,bank.values()))} for (kind,band),bank in self.banks.items()}

    @classmethod
    def build(cls, data, queries=32768, seed=20261111):
        rng=np.random.default_rng(seed);rows=set()
        for index in range(queries):
            s=int(rng.choice(data.valid_fit));end=int(data.ends[data.frame_episode[s]])
            # One draw, rounded continuous uniform, with raw final row allowed.
            r=rng.random();g=int(np.round((s+1)*r+end*(1-r)))
            rows.update(data.extract(s,g))
            if (index+1)%4096==0: print('pool queries',index+1,'unique labels',len(rows),flush=True)
        # Independently include real same-cell/nearby adjustment goals.
        for _ in range(queries):
            s=int(rng.choice(data.valid_fit));end=int(data.ends[data.frame_episode[s]])
            g=min(s+int(rng.integers(1,51)),end)
            d=data.distances[int(data.cells[s])].get(int(data.cells[g]),-1)
            if 0<=d<=2 and not reached(data.obs[s],data.obs[g]):
                q=data.first_hit(s,g);rows.add((s,q,g,g,1,-1))
        arr=np.asarray(sorted(rows),np.int32)
        arr=arr[~reached(data.obs[arr[:,0]],data.obs[arr[:,3]])]
        # Verify every emitted witness; checking each endpoint is vectorized.
        a,w,g,target,_,_=arr.T
        assert np.all((w>a)&(w-a<=50))
        assert np.all(data.fit_mask[a]&data.fit_mask[w]&data.fit_mask[g])
        assert np.array_equal(data.frame_episode[a],data.frame_episode[w])
        assert np.array_equal(data.frame_episode[a],data.frame_episode[g])
        assert np.all(reached(data.obs[w],data.obs[target]))
        assert not np.any(reached(data.obs[a],data.obs[target]))
        return cls(arr,data)

    def draw(self, size, rng):
        result=[]
        for _ in range(size):
            kind=0 if rng.random()<.8 else 1;band=int(rng.integers(3)) if kind==0 else -1
            bank=self.banks[kind,band]
            ep=int(rng.choice(list(bank)));visits=bank[ep];v=int(rng.choice(list(visits)))
            result.append(int(rng.choice(visits[v])))
        return self.rows[np.asarray(result)]


class Samplers:
    def __init__(self, data, pool, seed=0):
        self.data,self.pool=data,pool
        self.rngs={name:np.random.default_rng(np.random.SeedSequence([seed,i,20261111]))
                   for i,name in enumerate(('value','low_actor','mqe','proposal'))}

    def _sources(self, rng, n):
        s=rng.choice(self.data.valid_fit,n);end=self.data.ends[self.data.frame_episode[s]]
        return s,end

    def low(self, n):
        d=self.data;r=self.rngs['value'];s,end=self._sources(r,n)
        future=np.minimum(s+r.geometric(.01,n),end)
        random=r.choice(d.fit_frames,n);which=r.random(n)
        g=np.where(which<.2,s,np.where(which<.7,future,random))
        hit=reached(d.obs[s],d.obs[g]).astype(np.float32)
        r=self.rngs['low_actor'];a,ae=self._sources(r,n);u=np.minimum(a+r.integers(1,51,n),ae)
        for _ in range(100):
            bad=reached(d.obs[a],d.obs[u]);count=int(bad.sum())
            if not count: break
            a[bad],e=self._sources(r,count);u[bad]=np.minimum(a[bad]+r.integers(1,51,count),e)
        else: raise ValueError('Could not sample active local goals.')
        return dict(s=d.normalized[s],next_s=d.normalized[s+1],g=d.normalized[g],r=hit-1,m=1-hit,
                    actor_s=d.normalized[a],actor_next=d.normalized[a+1],u=d.normalized[u],action=d.actions[a])

    def mqe(self,n):
        d=self.data;r=self.rngs['mqe'];s,end=self._sources(r,n)
        goal=np.minimum(s+r.geometric(.005,n),end)
        k=np.minimum(r.geometric(.05,n),goal-s)
        k=np.where(r.random(n)<.2,1,k).astype(np.int32)
        assert np.all(k>=1) and np.all(s+k<=end)
        return dict(s=d.normalized[s],action=d.actions[s],next_s=d.normalized[s+k],g=d.normalized[goal],offset=k.astype(np.float32))

    def proposal(self,n):
        rows=self.pool.draw(n,self.rngs['proposal']);s,_,g,u,_,_=rows.T;d=self.data
        return dict(s=d.normalized[s],g=d.normalized[g],u=d.normalized[u],raw_u=d.obs[u])

    def get_state(self): return {k:r.bit_generator.state for k,r in self.rngs.items()}

    def set_state(self,states):
        for k,v in states.items(): self.rngs[k].bit_generator.state=v

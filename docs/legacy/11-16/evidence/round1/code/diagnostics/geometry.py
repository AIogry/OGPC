"""Privileged map diagnostics; graph distance is not a dynamics-optimal oracle."""
from collections import deque
import numpy as np


class MazeGraph:
    def __init__(self, env):
        e = env.unwrapped
        self.maze = np.asarray(e.maze_map).copy()
        self.unit = float(e._maze_unit)
        self.offset = np.array([e._offset_x, e._offset_y], float)
        self.cells = [tuple(x) for x in np.argwhere(self.maze == 0)]
        self.adjacency = {p: [q for di,dj in ((-1,0),(0,-1),(1,0),(0,1))
                             if self.free(q := (p[0]+di,p[1]+dj))] for p in self.cells}
        self.distances = {}
        for source in self.cells:
            d = {source:0};queue=deque([source])
            while queue:
                u=queue.popleft()
                for v in self.adjacency[u]:
                    if v not in d:d[v]=d[u]+1;queue.append(v)
            self.distances[source]=d

    def free(self, cell):
        i,j=cell
        return 0 <= i < self.maze.shape[0] and 0 <= j < self.maze.shape[1] and self.maze[i,j] == 0

    def cell(self, state):
        ij=np.floor((np.asarray(state)[:2]+self.offset+.5*self.unit)/self.unit).astype(int)
        return int(ij[1]),int(ij[0])

    def center(self, cell):
        return np.array([cell[1],cell[0]])*self.unit-self.offset

    def distance(self, a, b):
        return self.distances.get(self.cell(a),{}).get(self.cell(b),float('nan'))

    def path(self, a, b):
        start,goal=self.cell(a),self.cell(b)
        distance=self.distances.get(goal,{})
        if start not in distance:return []
        result=[start]
        while result[-1]!=goal:
            current=result[-1]
            next_cell=next(v for v in self.adjacency[current] if distance[v] < distance[current])
            result.append(next_cell)
        return result

    def audit(self, positions, goal):
        positions=np.asarray(positions)
        cells=[self.cell(x) for x in positions]
        sequence=[cells[0]]
        for cell in cells[1:]:
            if cell!=sequence[-1]:sequence.append(cell)
        distances=np.array([self.distance(x,goal) for x in positions])
        good=np.isfinite(distances)
        return {'steps':len(positions)-1,'initial_grid_distance':distances[0],
                'best_grid_distance':float(np.min(distances[good])) if good.any() else None,
                'final_grid_distance':distances[-1],
                'cell_transitions':len(sequence)-1,'distinct_cells':len(set(sequence)),
                'immediate_returns':sum(sequence[i]==sequence[i-2] for i in range(2,len(sequence))),
                'path_length':float(np.linalg.norm(np.diff(positions[:,:2],axis=0),axis=1).sum()),
                'never_left_start_cell':len(sequence)==1,
                'tail_100_displacement':float(np.linalg.norm(positions[-1,:2]-positions[max(0,len(positions)-101),:2])),
                'cell_sequence':sequence}


def summarize(values):
    a=np.asarray(values,float).reshape(-1);a=a[np.isfinite(a)]
    if not len(a):return {'n':0}
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'p05':float(np.quantile(a,.05)),'p95':float(np.quantile(a,.95)),
            'min':float(a.min()),'max':float(a.max())}

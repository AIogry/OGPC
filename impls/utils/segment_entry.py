"""Lossless full-library entry-only body search for translated locomotion segments."""
import contextlib
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.spatial import cKDTree

from impls.utils.baseline_support import read, sha, write


def _features(pos, vel, pj, vj):
    # Each coordinate differs by at most 1 for a widest-tolerance entry match.
    # A unit body axis rotated through theta moves at most 2 sin(theta/2).
    q = pos[:,3:7].astype(np.float64)
    q /= np.linalg.norm(q,axis=1)[:,None]
    w,x,y,z = q.T
    rot = 2.*np.sin(np.pi/12.)
    return np.column_stack((vel[:,:3].astype(np.float64)/.8, vel[:,3:6].astype(np.float64)/2.,
                            (1.-2*(y*y+z*z))/rot, 2*(x*y+w*z)/rot, pos[:,2].astype(np.float64)/.1,
                            pos[:,pj], vel[:,vj].astype(np.float64)/8.))


def _build(directory, pos, vel, ends):
    if pos.dtype != np.float32 or vel.dtype != np.float32:
        raise ValueError('Expected physical values stored in original float32 precision')
    # Widely dispersed joint coordinates prune most effectively. These projections
    # affect only traversal; every endpoint criterion is evaluated in the leaves.
    sample = slice(None,None,64)
    pj = np.argsort(np.std(pos[sample,7:].astype(np.float64),axis=0),kind='stable')[-3:]+7
    vj = np.argsort(np.std(vel[sample,6:].astype(np.float64),axis=0),kind='stable')[-4:]+6
    values = np.empty((len(pos), 9+len(pj)+len(vj)),np.float64)
    for lo in range(0,len(pos),65536):
        ix=slice(lo,lo+65536)
        values[ix]=_features(pos[ix],vel[ix],pj,vj)
    tree = cKDTree(values, leafsize=64, balanced_tree=True, compact_nodes=True)
    order = tree.indices.astype(np.int32)
    np.save(directory/'order.npy', order)
    rows = np.arange(len(pos),dtype=np.int32)
    remaining = np.repeat(ends,np.diff(np.r_[-1,ends]))-rows
    np.save(directory/'remaining.npy',remaining[order].astype(np.int32))
    packed = np.lib.format.open_memmap(directory/'physical.npy', mode='w+',dtype=np.float32,
                                       shape=(len(pos),pos.shape[1]+vel.shape[1]))
    for lo in range(0,len(pos),65536):
        ix = slice(lo,lo+65536)
        packed[ix,:pos.shape[1]] = pos[order[ix]]
        packed[ix,pos.shape[1]:] = vel[order[ix]]
    del packed
    nnode = tree.size
    nodes = np.full((nnode,5),-1,np.int32)
    splits = np.zeros(nnode,np.float64)
    bounds = np.empty((nnode,2,values.shape[1]),np.float64)
    cursor=0
    def store(node):
        nonlocal cursor
        current=cursor
        cursor+=1
        lo,hi=node.start_idx,node.end_idx
        nodes[current,:3] = (lo,hi,node.split_dim)
        if node.split_dim < 0:
            data = values[order[lo:hi]]
            bounds[current,0]=data.min(0)
            bounds[current,1]=data.max(0)
        else:
            splits[current]=node.split
            left,right=store(node.lesser),store(node.greater)
            nodes[current,3:]=(left,right)
            bounds[current,0]=np.minimum(bounds[left,0],bounds[right,0])
            bounds[current,1]=np.maximum(bounds[left,1],bounds[right,1])
        return current
    store(tree.tree)
    if cursor != nnode:
        raise ValueError('Incomplete kd-tree save')
    for name, array in [('nodes',nodes),('splits',splits),('bounds',bounds),('pj',pj),('vj',vj)]:
        np.save(directory/(name+'.npy'),array)


def _kernel():
    src=Path(__file__).with_suffix('.cpp')
    cache=Path(os.environ.get('SEGMENT_NATIVE_CACHE',tempfile.gettempdir())) / 'ogpc_entry'
    cache.mkdir(parents=True,exist_ok=True)
    lib=cache/(sha(src)+'.so')
    with (cache/'compile.lock').open('ab') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.is_file():
            tmp=lib.with_suffix('.tmp')
            subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(tmp)],
                           check=True)
            tmp.replace(lib)
    call=ctypes.CDLL(str(lib)).entry_query
    call.argtypes=[ctypes.c_void_p]*9+[ctypes.c_int]*4+[ctypes.c_void_p]*2
    call.restype=ctypes.c_int
    return call


def entry_matches(qpos,qvel,starts,ends,h,query_rows):
    """Yield query index, all legal entry-matched raw rows, and first matching tolerance index."""
    if qpos.shape[1] == 2:
        raise ValueError('Point entry is empty; use the legal window denominator directly')
    with contextlib.ExitStack() as stack:
        filename=getattr(qpos,'filename',None)
        if filename and (Path(filename).parent/'summary.json').is_file():
            prepared=Path(filename).parent
            summary=read(prepared/'summary.json')
            hashid=hashlib.sha256((summary['files']['qpos.npy']+summary['files']['qvel.npy']
                                   +summary['files']['ends.npy']+sha(__file__)).encode()).hexdigest()[:24]
            parent=prepared.parent.parent/'index'
            name='entry-'+prepared.name+'-'+hashid
        else:
            parent=Path(stack.enter_context(tempfile.TemporaryDirectory()))
            name='entry'
        parent.mkdir(exist_ok=True,parents=True)
        directory=parent/name
        if not directory.exists():
            with (parent/(name+'.lock')).open('ab') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if not directory.exists():
                    with tempfile.TemporaryDirectory(dir=parent) as temp:
                        work=Path(temp)/'index'
                        work.mkdir()
                        _build(work,qpos,qvel,ends)
                        write(work/'summary.json',dict(frames=len(qpos),projections='Root velocities, root height, rotated body axis and selected hinge coordinates; projected boxes expanded before exact refinement'))
                        os.rename(work,directory)
        def load(name):
            return np.load(directory/(name+'.npy'),mmap_mode='r',allow_pickle=False)
        packed,order,remaining,nodes,splits,bounds,pj,vj=(load(name) for name in
                                  ('physical','order','remaining','nodes','splits','bounds','pj','vj'))
        query_pos=np.ascontiguousarray(qpos[query_rows])
        query_vel=np.ascontiguousarray(qvel[query_rows])
        features=np.ascontiguousarray(_features(query_pos,query_vel,pj,vj))
        hit=np.empty(len(qpos),np.int32)
        level=np.empty(len(qpos),np.uint8)
        call=_kernel()
        args=[arr.ctypes.data for arr in (packed,order,remaining,nodes,splits,bounds)]
        for i in range(len(query_rows)):
            n=call(query_pos[i].ctypes.data,query_vel[i].ctypes.data,*args,features[i].ctypes.data,
                   qpos.shape[1],qvel.shape[1],features.shape[1],h,hit.ctypes.data,level.ctypes.data)
            yield i,hit[:n].copy(),level[:n].copy()


def entry_counts(qpos,qvel,starts,ends,h,query_rows):
    """Number of eligible windows in all other episodes satisfying only the entry predicate."""
    episodes=np.searchsorted(ends,query_rows)
    if qpos.shape[1]==2:
        counts=np.maximum(0,ends-starts-h+1)
        return np.repeat((counts.sum()-counts[episodes])[:,None],3,axis=1)
    result=np.empty((len(query_rows),3),np.int64)
    for i,rows,levels in entry_matches(qpos,qvel,starts,ends,h,query_rows):
        other=(rows<starts[episodes[i]])|(rows>ends[episodes[i]])
        result[i]=np.cumsum(np.bincount(levels[other],minlength=3))
    return result

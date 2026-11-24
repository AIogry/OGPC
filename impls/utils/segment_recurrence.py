"""Exact, fixed-h, leave-one-trajectory-out segment recurrence on raw locomotion states."""

import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


KAPPAS = np.array([.5, 1., 2.])
MODES = ('other', 'nonoverlap', 'all')
STAGES = ('displacement', 'displacement_entry', 'full')


def _kernel():
    source = Path(__file__).with_name('segment_recurrence_kernel.cpp')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    folder = Path(os.environ.get('SEGMENT_NATIVE_CACHE', Path(tempfile.gettempdir()) / f'ogpc-native-{os.getuid()}'))
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    binary = folder / f'displacements-{digest}.so'
    with (folder / f'displacements-{digest}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.exists():
            temporary = binary.with_suffix('.so.tmp')
            subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(source),'-o',str(temporary)],check=True)
            temporary.replace(binary)
    fn = ctypes.CDLL(str(binary)).displacements
    f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
    i64 = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
    i = ctypes.c_int
    fn.argtypes = [f32,i,i64,i64,i,i,i64,i,i,i64,i64,i64]
    fn.restype = i
    return fn


def _exit_levels(pos, vel, ref, rows):
    """Smallest tolerance index for full endpoint match, 3 for outside the widest tolerance."""
    a,b = pos[ref].astype(np.float64),pos[rows].astype(np.float64)
    v = vel[rows].astype(np.float64) - vel[ref].astype(np.float64)
    quat = b[:,3:7]
    quat /= np.sqrt(np.sum(quat*quat,axis=1))[:,None]
    original = a[3:7]/np.linalg.norm(a[3:7])
    dot = np.abs(np.sum(quat*original,axis=1))
    angle = 2*np.arccos(np.minimum(dot,1.))
    joints = b[:,7:]-a[7:]
    ev = v[:,6:]
    d = np.maximum.reduce([
        np.abs(b[:,2]-a[2])/.05, angle/np.deg2rad(15.),
        np.sqrt(np.mean(joints*joints,axis=1))/.2, np.max(np.abs(joints),axis=1)/.5,
        np.linalg.norm(v[:,:3],axis=1)/.4,np.linalg.norm(v[:,3:6],axis=1),
        np.sqrt(np.mean(ev*ev,axis=1))/1.5,np.max(np.abs(ev),axis=1)/4.,
    ])
    return np.searchsorted(KAPPAS,d,side='left')


def _displacement_levels(pos, q, rows, h):
    dq = pos[q+h,:2].astype(np.float64)-pos[q,:2].astype(np.float64)
    d = pos[rows+h,:2].astype(np.float64)-pos[rows,:2].astype(np.float64)
    err = np.linalg.norm(d-dq,axis=1)
    eps = np.minimum(.20,.02+.10*np.minimum(np.linalg.norm(d,axis=1),np.linalg.norm(dq)))
    return np.sum(err[:,None] > eps[:,None]*KAPPAS, axis=1, dtype=np.uint8)


def _mode_rows(rows, ep, q, a, h):
    return (rows[ep!=a], rows[(ep!=a)|(np.abs(rows-q)>=h)], rows[rows!=q])


def _legged_counts(result, pos, vel, starts, ends, h, queries):
    from impls.utils.segment_entry import entry_matches
    seen = np.zeros(len(queries),bool)
    for index,rows,entry in entry_matches(pos,vel,starts,ends,h,queries):
        if seen[index]:
            raise ValueError('Duplicate query from entrance index')
        seen[index] = True
        q = queries[index]
        a = np.searchsorted(starts,q,side='right')-1
        rows = np.asarray(rows,dtype=np.int64)
        ep = np.searchsorted(starts,rows,side='right')-1
        if not np.any((rows==q)&(entry==0)):
            raise ValueError('Self missing from strict entrance matches')
        other = ep!=a
        result['entry_M'][index] = np.bincount(entry[other],minlength=3).cumsum()
        both = np.maximum(entry,_displacement_levels(pos,q,rows,h))
        take = both<3
        rows,ep,both = rows[take],ep[take],both[take]
        full = np.maximum(both,_exit_levels(pos,vel,q+h,rows+h))
        if not np.any((rows==q)&(full==0)):
            raise ValueError('Self missing from strict full matches')
        for k in range(3):
            first = (ep!=a)&(both<=k)
            result['stage_M'][index,k,1] = first.sum()
            result['stage_N'][index,k,1] = np.unique(ep[first]).size
            passes = full<=k
            rows_k,ep_k = rows[passes],ep[passes]
            modes = _mode_rows(rows_k,ep_k,q,a,h)
            other_rows = modes[0]
            donors = np.unique(ep_k[ep_k!=a]).size
            for m,selected in enumerate(modes):
                result['M'][index,k,m] = len(selected)
                result['N'][index,k,m] = donors+int(len(selected)>len(other_rows))
                if selected.size:
                    result['witness'][index,k,m] = selected[0]
            delta = pos[other_rows,:2].astype(np.float64)-pos[q,:2].astype(np.float64)
            remote = other_rows[np.sum(delta*delta,axis=1)>=16.]
            if remote.size:
                result['distant_witness'][index,k]=remote[0]
    if not seen.all():
        raise ValueError('Entrance index left queries unfinished')


def _histogram(pos, starts, ends, h):
    # One record at a time avoids materializing many full physical-state rows.
    chunks = []
    for a,b in zip(starts,ends):
        if b-a < h:
            continue
        d = pos[a+h:b+1,:2].astype(np.float64)-pos[a:b+1-h,:2].astype(np.float64)
        chunks.append(np.floor(d/.10).astype(np.int32))
    pairs = np.concatenate(chunks)
    lo,hi=pairs.min(0),pairs.max(0)
    width=int(hi[1])-int(lo[1])+1
    key=(pairs[:,0].astype(np.int64)-lo[0])*width+pairs[:,1]-lo[1]
    counts=np.bincount(key)
    ids=np.flatnonzero(counts)
    cells=np.stack([ids//width+lo[0],ids%width+lo[1]],axis=1)
    return cells,counts[ids]


def _reference_body(qp,qv,p,v):
    """Independent direct normalized maximum over all component metrics."""
    pp=p.astype(np.float64); qq=qp.astype(np.float64)
    dv=v.astype(np.float64)-qv.astype(np.float64); dj=pp[:,7:]-qq[7:]
    # Normalize both quaternions explicitly before computing their dot product.
    quat=pp[:,3:7]/np.linalg.norm(pp[:,3:7],axis=1)[:,None]
    base=qq[3:7]/np.linalg.norm(qq[3:7])
    angles=2*np.arccos(np.clip(np.abs((quat*base).sum(axis=1)),0,1))
    distance=np.abs(pp[:,2]-qq[2])/.05
    for component in (angles/np.radians(15.), np.linalg.norm(dj,axis=1)/(.2*np.sqrt(dj.shape[1])),
                      np.max(np.abs(dj),axis=1)/.5, np.linalg.norm(dv[:,:3],axis=1)/.4,
                      np.linalg.norm(dv[:,3:6],axis=1),np.linalg.norm(dv[:,6:],axis=1)/(1.5*np.sqrt(dv.shape[1]-6)),
                      np.max(np.abs(dv[:,6:]),axis=1)/4.):
        np.maximum(distance,component,out=distance)
    return distance


def _brute(body,pos,vel,starts,ends,h,q):
    # Independent exhaustive reference: no range tree, entrance index, binned distances or candidate cutoffs.
    a = np.searchsorted(starts,q,side='right')-1
    d = pos[q+h,:2].astype(np.float64)-pos[q,:2].astype(np.float64)
    counts=np.zeros((3,3),np.int64); stages=counts.copy()
    n=np.zeros((3,3,len(starts)),bool); ns=n.copy()
    entry_only=np.zeros(3,np.int64); distant=np.zeros(3,bool)
    chunk_size=32768
    for lo in range(0,len(pos),chunk_size):
        rows=np.arange(lo,min(lo+chunk_size,len(pos)),dtype=np.int64)
        eps=np.searchsorted(starts,rows,side='right')-1
        legal=rows+h<=ends[eps]
        rows,eps=rows[legal],eps[legal]
        if not len(rows):continue
        ref=pos[rows,:2].astype(np.float64)
        delta=pos[rows+h,:2].astype(np.float64)-ref
        tol=np.minimum(.20,.02+.10*np.minimum(np.linalg.norm(delta,axis=1),np.linalg.norm(d)))
        dist=np.linalg.norm(delta-d,axis=1)
        if body=='point':
            entry=exit_distance=np.zeros(len(rows))
        else:
            entry=_reference_body(pos[q],vel[q],pos[rows],vel[rows])
            exit_distance=_reference_body(pos[q+h],vel[q+h],pos[rows+h],vel[rows+h])
        separated=np.sum((ref-pos[q,:2])**2,axis=1)>=16.
        other=eps!=a
        for k,kappa in enumerate(KAPPAS):
            entry_ok=entry<=kappa
            level=dist<=kappa*tol
            final=level&entry_ok&(exit_distance<=kappa)
            entry_only[k]+=np.sum(other&entry_ok)
            distant[k]|=np.any(separated&other&final)
            for m,keep in enumerate([other,other|(np.abs(rows-q)>=h),rows!=q]):
                good=final&keep
                counts[k,m]+=good.sum()
                n[k,m,eps[good]]=True
            for s,good in enumerate([other&level,other&level&entry_ok,other&final]):
                stages[k,s]+=good.sum()
                ns[k,s,eps[good]]=True
    return dict(M=counts,N=n.sum(axis=-1),stage_M=stages,stage_N=ns.sum(axis=-1),entry_M=entry_only,distant=distant)


def search_h(body,qpos,qvel,episode_starts,episode_ends,h,query_rows,audit_indices=()):
    """Return three operating points and source modes for each registered absolute query row."""
    pos,vel=qpos,qvel
    starts,ends,queries=(np.ascontiguousarray(v,dtype=np.int64) for v in (episode_starts,episode_ends,query_rows))
    if body not in ('point','ant','humanoid') or not (1<=h<=100):
        raise ValueError('Invalid dataset or exact window length')
    if pos.dtype!=np.float32 or not pos.flags.c_contiguous:
        raise ValueError('Index expects C contiguous float32 raw qpos')
    if len(starts)!=len(ends) or starts[0]!=0 or ends[-1]!=len(pos)-1 or np.any(starts[1:]!=ends[:-1]+1):
        raise ValueError('Incomplete episode bounds')
    epi=np.searchsorted(starts,queries,side='right')-1
    if np.any(epi<0) or np.any(queries+h>ends[epi]):
        raise ValueError('Out-of-episode query')
    window_count=np.maximum(0,ends-starts-h+1)
    Q=len(queries)
    shape=(Q,3,3)
    disp=np.empty((Q,3,6),np.int64)
    witness=np.full(shape,-1,np.int64);remote=np.full((Q,3),-1,np.int64)
    if _kernel()(pos,pos.shape[1],starts,ends,len(starts),h,queries,Q,body=='point',disp,witness,remote):
        raise RuntimeError('Displacement search kernel failed')
    result=dict(M=np.zeros(shape,np.int64),N=np.zeros(shape,np.int64),stage_M=np.zeros(shape,np.int64),
                stage_N=np.zeros(shape,np.int64),entry_M=np.zeros((Q,3),np.int64),
                witness=witness,distant_witness=remote)
    result['stage_M'][:,:,0]=disp[:,:,0];result['stage_N'][:,:,0]=disp[:,:,1]
    if body=='point':
        for m in range(3):
            result['M'][:,:,m]=disp[:,:,0]+(disp[:,:,m+1] if m else 0)
            result['N'][:,:,m]=disp[:,:,1]+(disp[:,:,m+3] if m else 0)
        result['entry_M'][:]=(window_count.sum()-window_count[epi])[:,None]
        for s in (1,2):
            result['stage_M'][:,:,s]=disp[:,:,0];result['stage_N'][:,:,s]=disp[:,:,1]
    else:
        # The first kernel's own-episode examples establish displacement only.
        # Legged witnesses must pass the physical conditions at both ends.
        result['witness'].fill(-1)
        result['distant_witness'].fill(-1)
        _legged_counts(result,pos,vel,starts,ends,h,queries)
    result['distant']=result['distant_witness']>=0
    for name in ('N','M'):
        result['stage_'+name][:,:,2]=result[name][:,:,0]
        values=result[name]
        if np.any(np.diff(values,axis=1)<0) or np.any(np.diff(values,axis=2)<0):
            raise ValueError(f'Nonmonotone {name}')
        if np.any(np.diff(result['stage_'+name],axis=2)>0):
            raise ValueError(f'Adding constraints increased {name}')
    if np.any(result['N'][:,:,2]>result['N'][:,:,0]+1) or np.any(result['N']>result['M']):
        raise ValueError('Donor trajectory count invariant failed')
    if not np.array_equal(result['M']>0,result['witness']>=0):
        raise ValueError('Positive count with missing witness')
    hist_xy,hist_count=_histogram(pos,starts,ends,h)
    if hist_count.sum()!=window_count.sum():
        raise ValueError('Displacement histogram lost windows')
    audits=np.asarray(audit_indices,dtype=np.int64)
    for idx in audits:
        reference=_brute(body,pos,vel,starts,ends,h,queries[idx])
        for name,expected in reference.items():
            if not np.array_equal(expected,result[name][idx]):
                raise ValueError(f'{body} h={h} row={queries[idx]} brute mismatch {name}: {expected} versus {result[name][idx]}')
    return dict(**result,h=h,query_rows=queries,total_windows=window_count.sum(),
                eligible_episodes=np.count_nonzero(window_count),hist_xy=hist_xy,hist_count=hist_count,
                audit_indices=audits,audit_query_rows=queries[audits],audit_passed=True)


def hand_cases():
    """Small human-countable examples for direction, overlap, donor deduplication and physical endpoints."""
    starts=np.array([0,7,14]);ends=starts+6
    x=np.array([np.arange(7)*.1,10+np.arange(7)*.1,20-np.arange(7)*.1]).reshape(-1)
    pos=np.zeros((21,2),np.float32);pos[:,0]=x;vel=np.zeros_like(pos)
    r=search_h('point',pos,vel,starts,ends,2,[0,4],audit_indices=[0,1])
    for query in (0,1):
        np.testing.assert_array_equal(r['M'][query],np.tile([5,8,9],(3,1)))
        np.testing.assert_array_equal(r['N'][query],np.tile([1,2,2],(3,1)))
        assert r['distant'][query].all()
    # Exactly one window in each record; third has a matching entrance and a 60 deg exit tilt.
    p=np.zeros((6,15),np.float32);p[:,2]=1.;p[:,3]=1.
    p[:,0]=[0,.2,10,10.2,20,20.2];p[2:4,3]=-1
    p[5,3]=np.cos(np.pi/6);p[5,4]=np.sin(np.pi/6)
    v=np.zeros((6,14),np.float32)
    r=search_h('ant',p,v,[0,2,4],[1,3,5],1,[0],audit_indices=[0])
    np.testing.assert_array_equal(r['N'][0],np.ones((3,3),dtype=int))
    np.testing.assert_array_equal(r['stage_N'][0],np.tile([2,2,1],(3,1)))
    np.testing.assert_array_equal(r['entry_M'][0],[2,2,2])
    return dict(passed=True, point_expected_window_counts=[5,8,9],point_expected_donor_counts=[1,2,2],
                ant_expected_stage_counts=[2,2,1], duration_ends_checked=True,
                sign_invariant_quaternion=True,overlapping_and_adjacent_checked=True)

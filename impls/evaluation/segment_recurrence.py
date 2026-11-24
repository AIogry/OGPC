"""Design-weighted summaries for exhaustive donor searches on sampled query segments."""
import csv
from pathlib import Path

import numpy as np
from scipy.special import gammaln

from impls.utils.baseline_support import read, sha, write

BODIES = ('point','ant','humanoid')
KAPPAS = (.5,1.,2.)
MODES = ('other','nonoverlap','all')
STAGES = ('displacement','displacement_entry','full')
KS = (1,3,10)
BLOCKS = ((1,10),(11,30),(31,50),(51,100))
PROGRESSIONS = ('net_ge_0.1m','short_net_path_ge_0.3m','short_net_rotation_ge_15deg','remaining')
T_BIN = ((0,1),(1,2),(2,5),(5,20),(20,100),(100,np.inf))


def write_table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def quantiles(values,weights,probs=(.5,.9)):
    if len(values)==0: return [None]*len(probs)
    order=np.argsort(values,kind='stable')
    cdf=np.cumsum(weights[order],dtype=np.float64)
    indices=np.searchsorted(cdf,cdf[-1]*np.array(probs)-1e-13*cdf[-1])
    return values[order[indices]].tolist()


def m0_hit(n,k):
    """Uniform sample of at most 1000 distinct eligible other records, without replacement."""
    n=np.asarray(n)
    k=np.asarray(k)
    m=np.minimum(1000,k)
    ok=(n>0)&(k-n>=m)
    result=(n>0).astype(float)
    rows=k[ok]; donors=n[ok]; size=m[ok]
    # log P(no hit) = log choose(k-n,m) - log choose(k,m).
    log_empty=(gammaln(rows-donors+1)-gammaln(rows-donors-size+1)
               -gammaln(rows+1)+gammaln(rows-size+1))
    result[ok]=-np.expm1(np.minimum(log_empty,0.))
    return result


def cluster_weights(episodes,body):
    """One draw of trajectory multiplicities per replicate shared across all query groups."""
    panel=np.unique(episodes)
    weights=np.empty((2000,len(panel)),np.uint16)
    rng=np.random.default_rng(np.random.SeedSequence([20261121,BODIES.index(body),99]))
    for i in range(0,2000,40):
        draw=rng.integers(len(panel),size=(40,len(panel)),dtype=np.int32)
        for j,ix in enumerate(draw):
            weights[i+j]=np.bincount(ix,minlength=len(panel))
    return panel,weights


def load_rows(root,body):
    folder=root/'inputs'/body
    with np.load(folder/'queries.npz') as z:
        q={key:z[key] for key in z.files}
    starts=np.load(folder/'starts.npy')
    pos=np.load(folder/'qpos.npy',mmap_mode='r')
    n=len(q['episode']); lengths=np.load(folder/'ends.npy')-starts
    arrays={key:np.empty((n,3,3),np.int64) for key in ('N','M','stage_N','stage_M')}
    arrays.update(entry_M=np.empty((n,3),np.int64),distant=np.empty((n,3),bool),
                  candidates=np.empty(n,np.int64),candidate_windows=np.empty(n,np.int64))
    hist={}; counts_index=[]; examples=[]; complete=np.zeros(n,bool)
    if not np.array_equal(q['query_id'],np.arange(n)):
        raise ValueError('Expected dense registered query ids in canonical order')
    for h in range(1,101):
        file=root/'counts'/body/f'h_{h:03d}.npz'
        with np.load(file,allow_pickle=False) as z:
            ids=z['query_id'].astype(np.int64)
            expected=np.flatnonzero(q['h']==h)
            if (int(z['h'])!=h or not np.array_equal(np.sort(ids),expected)
                    or not np.array_equal(z['query_rows'],q['row'][ids])):
                raise ValueError(f'Query identity mismatch at {file}')
            for key in ('N','M','stage_N','stage_M','entry_M','distant'):
                arrays[key][ids]=z[key]
            windows=np.maximum(lengths-h+1,0)
            K=int((windows>0).sum()); W=int(windows.sum())
            if (int(z['eligible_episodes']),int(z['total_windows']))!=(K,W):
                raise ValueError(f'Donor eligibility differs at {file}')
            arrays['candidates'][ids]=K-1
            arrays['candidate_windows'][ids]=W-windows[q['episode'][ids]]
            # One deterministic first positive per exact h × tolerance × explanation.
            # The gain examples ensure the retrieved donor is the query's own other segment.
            M=z['M']; witness=z['witness']; remote=z['distant_witness']
            for j,kappa in enumerate(KAPPAS):
                selections=(('other',M[:,j,0]>0,witness[:,j,0]),
                            ('same_nonoverlap_only',(M[:,j,0]==0)&(M[:,j,1]>0),witness[:,j,1]),
                            ('same_overlap_only',(M[:,j,1]==0)&(M[:,j,2]>0),witness[:,j,2]),
                            ('other_start_ge_4m',remote[:,j]>=0,remote[:,j]))
                for reason,valid,wrow in selections:
                    indices=np.flatnonzero(valid)
                    if not len(indices): continue
                    ii=indices[np.argmin(ids[indices])]
                    qid=ids[ii]; qr=int(q['row'][qid]); dr=int(wrow[ii])
                    dep=int(np.searchsorted(starts,dr,side='right')-1)
                    if dr<0 or dr==qr or dr+h>starts[dep]+lengths[dep]:
                        raise ValueError(f'Invalid example window in {file}')
                    same=dep==q['episode'][qid]
                    if same:
                        actual='same_nonoverlap' if abs(qr-dr)>=h else 'same_overlap'
                    else:
                        actual='other'
                    if (reason.startswith('other') and same) or (reason.startswith('same') and actual+'_only'!=reason):
                        raise ValueError('Incorrect donor source on saved witness')
                    xy=pos[qr,:2].astype(float); dxy=pos[dr,:2].astype(float)
                    distance=float(np.linalg.norm(xy-dxy))
                    if reason=='other_start_ge_4m' and distance<4.: raise ValueError('Invalid remote witness')
                    delta=pos[dr+h,:2].astype(float)-dxy
                    examples.append(dict(body=body,h=h,block=int(q['block'][qid]),kappa=kappa,reason=reason,
                        source=actual,query_id=qid,query_episode=q['episode'][qid],query_start=q['start'][qid],
                        donor_episode=dep,donor_start=dr-starts[dep],query_row=qr,donor_row=dr,
                        start_separation_m=distance,query_x=xy[0],query_y=xy[1],donor_x=dxy[0],donor_y=dxy[1],
                        query_dx=q['dx'][qid],query_dy=q['dy'][qid],donor_dx=delta[0],donor_dy=delta[1],
                        query_path_length=q['path_length'][qid],query_motion_group=q['motion_group'][qid],
                        count_file=str(file.relative_to(root))))
            bins=z['hist_xy'].astype(np.int32); freq=z['hist_count'].astype(np.int64)
            if len(bins)!=len(freq) or np.any(freq<=0) or freq.sum()!=W:
                raise ValueError(f'Full-library signed displacement histogram differs at {file}')
            hist[h]=(bins,freq)
            counts_index.append(dict(body=body,h=h,query_rows=len(ids),query_episodes=len(np.unique(q['episode'][ids])),
                                     eligible_donor_episodes=K,all_donor_windows=W,
                                     path=str(file.relative_to(root)),sha256=sha(file)))
        complete[ids]=True
    if (not complete.all() or np.any(arrays['entry_M'] > arrays['candidate_windows'][:,None])
            or np.any(arrays['M'][:,:,0]>arrays['entry_M'])
            or np.any(arrays['N'][:,:,0]>arrays['candidates'][:,None])):
        raise ValueError(f'Invalid eligibility/entry denominators for {body}')
    if (not np.array_equal(arrays['stage_N'][:,:,-1],arrays['N'][:,:,0])
            or not np.array_equal(arrays['stage_M'][:,:,-1],arrays['M'][:,:,0])):
        raise ValueError('Support stage totals differ from other-episode counts')
    return q,arrays,hist,counts_index,examples


def design(q,N,body):
    panel,resample=cluster_weights(q['episode'],body)
    weights=np.zeros(len(q['episode']))
    # Store h-specific replicate estimates. A block uses an unweighted mean over its h.
    reps=np.empty((100,2000,3,3,3),dtype=np.float64)
    for h in range(1,101):
        rows=np.flatnonzero(q['h']==h)
        ep,inv,count=np.unique(q['episode'][rows],return_inverse=True,return_counts=True)
        weights[rows]=1./(len(ep)*count[inv])
        rates=np.zeros((len(ep),3,3,3))
        flags=N[rows,...,None]>=KS
        np.add.at(rates,inv,flags)
        rates/=count[:,None,None,None]
        multiplicities=resample[:,np.searchsorted(panel,ep)].astype(float)
        den=multiplicities.sum(axis=1)
        if (den==0).any():
            raise ValueError('Bootstrap produced an empty exact-duration stratum')
        reps[h-1]=(multiplicities@rates.reshape(len(ep),-1)).reshape(2000,3,3,3)/den[:,None,None,None]
    return weights,reps


def frequency_fields(out,values,w,name):
    valid=np.isfinite(values)
    mass=w[valid].sum()
    median,p90=quantiles(values[valid],w[valid])
    out.update({name+'_comparable_queries':int(valid.sum()),name+'_missing_queries':int((~valid).sum()),
                name+'_mean':float(w[valid]@values[valid]/mass) if mass else None,
                name+'_median':median,name+'_p90':p90})


def summarize_group(tables,body,lo,hi,q,a,indices,weights,reps,counts_index,seconds):
    ix=indices; w=weights[ix]/(hi-lo+1)
    if not np.isclose(w.sum(),1.,atol=1e-12): raise ValueError('Non-unit query mass')
    def mass(mask):
        # Set endpoints exactly on homogeneous groups, even when rational weights round off.
        return 1. if np.all(mask) else float(np.clip(w[mask].sum(),0.,1.))
    if lo==hi: kind='h'
    elif (lo,hi) in BLOCKS: kind='block'
    else: kind='all_h'
    g=dict(body=body,group=kind,h_min=lo,h_max=hi,seconds_min=lo*seconds,seconds_max=hi*seconds)
    common=dict(queries=len(ix),query_episodes=len(np.unique(q['episode'][ix])),
                eligible_donor_episodes_min=min(row['eligible_donor_episodes'] for row in counts_index[lo-1:hi]),
                eligible_donor_episodes_max=max(row['eligible_donor_episodes'] for row in counts_index[lo-1:hi]),
                all_donor_windows=sum(row['all_donor_windows'] for row in counts_index[lo-1:hi]),
                other_candidate_windows_over_queries=int(a['candidate_windows'][ix].sum()))
    for j,kappa in enumerate(KAPPAS):
        n=a['N'][ix,j]; m=a['M'][ix,j]
        for mode,name in enumerate(MODES):
            counts=n[:,mode]; median,p90=quantiles(counts,w)
            support=dict(**g,kappa=kappa,mode=name,**common,N_mean=float(w@counts),N_median=median,N_p90=p90,
                         M_mean=float(w@m[:,mode]),M_sum=int(m[:,mode].sum()))
            for low,high in T_BIN:
                mask=(counts>=low)&(counts<high)
                support[f'N_bin_{low}_queries']=int(mask.sum())
                support[f'N_bin_{low}_mass']=mass(mask)
            tables['donor_support'].append(support)
            for ki,k in enumerate(KS):
                good=counts>=k
                boot=reps[:,j,mode,ki]
                low,high=np.quantile(boot,[.025,.975])
                tables['recurrence'].append(dict(**g,kappa=kappa,mode=name,k=k,raw_hits=int(good.sum()),
                    rate=mass(good),ci_lo=float(low),ci_hi=float(high),**common))
        for ki,k in enumerate(KS):
            for extra,base in [(1,0),(2,0),(2,1)]:
                gain=(n[:,extra]>=k)&(n[:,base]<k)
                ci=np.quantile(reps[:,j,extra,ki]-reps[:,j,base,ki],[.025,.975])
                tables['paired_gains'].append(dict(**g,kappa=kappa,k=k,inclusive=MODES[extra],baseline=MODES[base],
                    raw_gained=int(gain.sum()),queries=len(ix),gain=mass(gain),ci_lo=ci[0],ci_hi=ci[1]))
        sn=a['stage_N'][ix,j]; sm=a['stage_M'][ix,j]
        for si,stage in enumerate(STAGES):
            vals=sn[:,si]; median,p90=quantiles(vals,w)
            for k in KS:
                good=vals>=k
                prev=sn[:,si-1]>=k if si else good
                tables['stages'].append(dict(**g,kappa=kappa,stage=stage,k=k,queries=len(ix),raw_hits=int(good.sum()),
                    rate=mass(good),rate_lost_from_previous=mass(prev&~good),mean_N=w@vals,
                    mean_M=w@sm[:,si],median_N=median,p90_N=p90,
                    mean_N_lost_from_previous=w@(sn[:,si-1]-vals) if si else 0.))
        den=a['candidate_windows'][ix]; entry=a['entry_M'][ix,j]; K=a['candidates'][ix]
        out=dict(**g,kappa=kappa,queries=len(ix),other_matched_windows_sum=int(m[:,0].sum()),
                 other_legal_windows_sum=int(den.sum()),entry_matched_other_windows_sum=int(entry.sum()),
                 distant_raw_hits=int(a['distant'][ix,j].sum()),distant_rate=mass(a['distant'][ix,j]),
                 mean_m0_hit=float(w@m0_hit(n[:,0],K)))
        frequency_fields(out,m[:,0]/den,w,'other_window_frequency')
        cond=np.divide(m[:,0],entry,out=np.full(len(ix),np.nan),where=entry>0)
        frequency_fields(out,cond,w,'given_entry_frequency')
        frequency_fields(out,n[:,0]/K,w,'other_donor_fraction')
        tables['frequencies'].append(out)
    for code,motion in enumerate(PROGRESSIONS,1):
        keep=q['motion_group'][ix]==code
        hits=keep&(a['N'][ix,1,0]>=1)
        group_mass=mass(keep)
        tables['motion'].append(dict(**g,motion=motion,queries=int(keep.sum()),group_mass=group_mass,raw_hits=int(hits.sum()),
                                     rate=mass(hits)/group_mass if group_mass else None))
    if body!='point':
        entry=np.searchsorted([.1,.5,1.],q['entry_speed'][ix],side='right')
        exit_=np.searchsorted([.1,.5,1.],q['exit_speed'][ix],side='right')
        for i in range(4):
            for j in range(4):
                selected=(entry==i)&(exit_==j)
                tables['endpoint_speeds'].append(dict(**g,entry_bin=i,exit_bin=j,raw=int(selected.sum()),mass=mass(selected)))
        angles=np.rad2deg(q['root_angle'][ix])
        for lower,upper in zip((0,5,15,30,60,90,120),(5,15,30,60,90,120,180)):
            selected=(angles>=lower)&((angles<upper) if upper<180 else (angles<=upper))
            tables['root_rotation'].append(dict(**g,degree_min=lower,degree_max=upper,raw=int(selected.sum()),mass=mass(selected)))


def donor_distribution(dest,body,hist):
    """Sparse exact-h signed counts and equally normalized block masses, with a visual map."""
    keys=[];counts=[];offsets=[0]
    maps=[]
    for b,(lo,hi) in enumerate(BLOCKS,1):
        cells=[];masses=[]
        for h in range(lo,hi+1):
            bins,num=hist[h]
            keys.append(bins);counts.append(num);offsets.append(offsets[-1]+len(num))
            cells.append(bins);masses.append(num/(num.sum()*(hi-lo+1)))
        xy,inv=np.unique(np.concatenate(cells),axis=0,return_inverse=True)
        prob=np.bincount(inv.reshape(-1),weights=np.concatenate(masses))
        if not np.isclose(prob.sum(),1.):raise ValueError('Non-unit displacement probability')
        maps.append((xy,prob))
    np.savez_compressed(dest/f'{body}_displacement.npz',h_offsets=offsets,xy_bin=np.concatenate(keys),
                        window_counts=np.concatenate(counts),block_offsets=np.r_[0,np.cumsum([len(p) for _,p in maps])],
                        block_xy_bin=np.concatenate([xy for xy,_ in maps]),block_probability=np.concatenate([p for _,p in maps]))
    return maps


def plot_support(dest,distributions):
    from matplotlib import use
    use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig,axes=plt.subplots(3,4,figsize=(14,10),constrained_layout=True)
    cmap=plt.get_cmap('viridis').copy()
    cmap.set_bad('white')
    all_max=max(prob.max() for maps in distributions.values() for _,prob in maps)
    all_min=min(prob.min() for maps in distributions.values() for _,prob in maps)
    norm=LogNorm(vmin=all_min,vmax=all_max)
    for i,body in enumerate(BODIES):
        for j,(bins,prob) in enumerate(distributions[body]):
            lo=bins.min(0); hi=bins.max(0)
            grid=np.full(tuple((hi-lo+1)[::-1]),np.nan)
            grid[bins[:,1]-lo[1],bins[:,0]-lo[0]]=prob
            ax=axes[i,j]
            im=ax.imshow(grid,extent=[lo[0]*.1,(hi[0]+1)*.1,lo[1]*.1,(hi[1]+1)*.1],origin='lower',
                         aspect='equal',norm=norm,cmap=cmap,interpolation='nearest',rasterized=True)
            ax.set_xlabel('Δx (m)'); ax.set_ylabel('Δy (m)')
            ax.set_title(f'{body.capitalize()} • {BLOCKS[j][0]}–{BLOCKS[j][1]} steps',fontsize=10)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.65,label='Probability per 0.10 m × 0.10 m bin')
    fig.savefig(dest/'displacement_support.png',dpi=160)
    plt.close(fig)


def lookup(rows,**filters):
    return next(r for r in rows if all(r[k]==v for k,v in filters.items()))


def percent(x):
    return '无样本' if x is None else f'{100*x:.2f}%'


def interval(row,key,precision=2):
    return f"{100*row[key]:.{precision}f} [{100*row['ci_lo']:.{precision}f}, {100*row['ci_hi']:.{precision}f}]"


def write_findings(root,tables):
    def select(tab,body,lo,hi,**conditions):
        return lookup(tables[tab],body=body,h_min=lo,h_max=hi,**conditions)
    rec='recurrence'; sup='donor_support'; gains='paired_gains'; freq='frequencies'
    def main(body,lo,hi,**kw):
        return select(rec,body,lo,hi,mode='other',k=1,kappa=kw.get('kappa',1.))
    doc=['# Giant-Stitch 实录片段在其他轨迹中的复现','',
         '从一条查询轨迹取出实际片段，到同身体、同控制步数的其他完整训练记录中穷尽检索。判据允许 XY 平移，按预设容差同时要求有向净位移、入口身体状态、出口身体状态匹配。Point 的身体端点块为空。','',
         '| 身体 | 异轨命中 / 抽样查询 | 异轨复现率 % [95% 区间] | 不同异轨供体数 中位 / P90 | 同轨非重叠新增覆盖（百分点） | 加入重叠后再增（百分点） |',
         '|---|---:|---:|---:|---:|---:|']
    for body in BODIES:
        r=main(body,1,100); d=select(sup,body,1,100,mode='other',kappa=1.)
        ng=select(gains,body,1,100,inclusive='nonoverlap',baseline='other',k=1,kappa=1.)
        ov=select(gains,body,1,100,inclusive='all',baseline='nonoverlap',k=1,kappa=1.)
        doc.append(f"| {body.capitalize()} | {r['raw_hits']:,}/{r['queries']:,} | {interval(r,'rate',3)} | {d['N_median']:,} / {d['N_p90']:,} | {interval(ng,'gain',3)} | {interval(ov,'gain',3)} |")
    doc.extend(['','主判据为原容差下至少 1 条不同异轨供体。总览对 1–100 每个精确步长等权。原始命中数和查询数直接清点抽样账本。各块均抽同等数量的查询轨迹，但包含的步长数不同，因此总体设计加权率与原始计数之比可以不同。区间按整条查询轨迹重采样 2,000 次，条件于固定供体库。同一查询 ID 所属轨迹在各步长、口径和容差中共享重采样权重。','',
                '## 时长、供体数和同轨增量','',
                '| 身体 | h（步） | 命中 / 查询 | 异轨复现率 % [95% 区间] | 异轨 ≥3 / ≥10 条 | 异轨供体中位 / P90 | 本轨非重叠独有查询 | 非重叠增量（百分点） | 起点相隔 ≥4 m 的异轨复现 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for body in BODIES:
        for lo,hi in BLOCKS:
            r=main(body,lo,hi);d=select(sup,body,lo,hi,mode='other',kappa=1.)
            p3=select(rec,body,lo,hi,k=3,mode='other',kappa=1.)
            p10=select(rec,body,lo,hi,k=10,mode='other',kappa=1.)
            ng=select(gains,body,lo,hi,inclusive='nonoverlap',baseline='other',k=1,kappa=1.)
            f=select(freq,body,lo,hi,kappa=1.)
            doc.append(f"| {body.capitalize()} | {lo}–{hi} | {r['raw_hits']:,}/{r['queries']:,} | {interval(r,'rate')} | {percent(p3['rate'])} / {percent(p10['rate'])} | {d['N_median']:,} / {d['N_p90']:,} | {ng['raw_gained']:,} | {interval(ng,'gain')} | {percent(f['distant_rate'])} |")
    doc.extend(['','只要异轨已有至少一段匹配，该供体轨迹就贡献一个 ID。非重叠口径允许本轨迹其余动作区间，两个区间可以共享一个端点。全部其他窗口径允许时间重叠，两种口径都排除查询本身。','','## 相同模拟时长的比较','',
                '每格依次列全库异轨命中率与从其他合格轨迹中均匀无放回取至多 1,000 条时的期望命中率。各身体使用同一物理时长对应的自身步长。','',
                '| 秒 | Point | Ant | Humanoid |','|---:|---:|---:|---:|'])
    for seconds in (.1,.5,1.,2.,2.5):
        cells=[]
        for body in BODIES:
            h=round(seconds/(.025 if body=='humanoid' else .1))
            r=main(body,h,h);f=select(freq,body,h,h,kappa=1.)
            cells.append(f"{percent(r['rate'])} / {percent(f['mean_m0_hit'])} (h={h})")
        doc.append('| '+f'{seconds:g} | '+' | '.join(cells)+' |')
    shifts=[]
    for body in BODIES:
        d1=main(body,1,10)['rate']; d4=main(body,51,100)['rate']
        direction='下降' if d4<d1 else ('上升' if d4>d1 else '变化')
        shifts.append(f"{body.capitalize()} {direction} {100*abs(d4-d1):.2f} 个百分点")
    doc.extend(['','按控制步计，从 1–10 步组到 51–100 步组的异轨复现率变化为 '+'，'.join(shifts)+'。'])
    doc.extend(['','等库规模按超几何概率对每条查询求期望。轨迹长度、身体状态维数和数据分布仍然因身体而异。','','## 容差和身体端点','',
                '| 身体 | h（步） | 半倍容差 | 主容差 | 双倍容差 | 主容差仅位移 → 加入口 → 加出口 |',
                '|---|---:|---:|---:|---:|---:|'])
    for body in BODIES:
        for lo,hi in BLOCKS:
            rates=[percent(main(body,lo,hi,kappa=k)['rate']) for k in KAPPAS]
            funnel=[percent(select('stages',body,lo,hi,k=1,kappa=1.,stage=s)['rate']) for s in STAGES]
            doc.append('| '+' | '.join([body.capitalize(),f'{lo}–{hi}',*rates,' → '.join(funnel)])+' |')
    doc.extend(['','完整三元组邻域的稀疏程度也可按窗口而非逐轨命中来量化。下表对 1–100 各步长等权，均值按查询设计权重计算，条件频率只在至少有一个异轨入口窗口达标的查询中汇总。','',
                '| 身体 | 仅位移 → 加入口 → 加出口（异轨复现率） | 匹配窗占全部异轨窗比例 | 给定入口的匹配窗比例 | 入口空分母 / 查询 |',
                '|---|---:|---:|---:|---:|'])
    for body in BODIES:
        funnel=[percent(select('stages',body,1,100,k=1,kappa=1.,stage=s)['rate']) for s in STAGES]
        fr=select(freq,body,1,100,kappa=1.)
        conditional=fr['given_entry_frequency_mean']
        cf='无可比样本' if conditional is None else f'{conditional:.5g}'
        doc.append(f"| {body.capitalize()} | {' → '.join(funnel)} | {fr['other_window_frequency_mean']:.5g} | {cf} | {fr['given_entry_frequency_missing_queries']:,}/{fr['queries']:,} |")
    doc.extend(['','## 运动类型与库存分布','',
                '以下按 1–100 步等权汇总，再在运动组内归一，给出主判据的设计加权率及该组原始命中数 / 查询数。',
                '','| 身体 | 净位移 ≥0.10 m | 小净位移、路长 ≥0.30 m | 余下片段中根转角 ≥15° | 其余低位移 |',
                '|---|---:|---:|---:|---:|'])
    for body in BODIES:
        cells=[]
        for motion in PROGRESSIONS:
            e=select('motion',body,1,100,motion=motion)
            cells.append(f"{percent(e['rate'])} ({e['raw_hits']:,}/{e['queries']:,})")
        doc.append('| '+' | '.join([body.capitalize(),*cells])+' |')
    doc.extend(['','![各身体四个时长块的有向净位移二维质量分布](analysis/displacement_support.png)','',
                '上图采用 0.10 m 的有符号二维 XY 位移箱，同一颜色对应同一概率质量。各面板使用实际数据的坐标范围，坐标单位均为米。每个精确 h 先对所有合法供体窗归一，再在时长块内等权合并。颜色轴为对数，白色表示没有观测到该箱。','',
                '## 统计口径与账本','',
                '每条查询轨迹在每块分到一个精确 h，通常抽两个合法起点。每个 h 内先对一条轨迹的起点取均值，再对分到该 h 的查询轨迹等权平均。时长块最后对 h 等权。加权中位数和 P90 为累积质量第一次达到相应分位的供体数。所有计数保留并纳入零。',
                '',
                '- [四块主表及全部口径与容差](analysis/block_main.csv)、[每个精确 h 与每块的复现率及分母](analysis/recurrence.csv)、[三个来源口径之间的配对增量](analysis/paired_gains.csv)、[供体轨迹数、窗口数和含零直方图](analysis/donor_support.csv)。直方图以 0、1、2、5、20、100 为各档左边界。',
                '- [位移、入口、出口逐阶段支持和损失](analysis/stages.csv)、[窗口邻域频率与入口条件频率](analysis/frequencies.csv)、[按运动类型的复现率](analysis/motion.csv)。条件频率用全库所有异轨入口达标的窗口作分母。空分母的查询只从该项统计中剔除，列出无可比数。邻域允许相互重叠。',
                '- [等物理时长对照](analysis/equal_seconds.csv)、[入口与出口平面速度联合频数](analysis/endpoint_speeds.csv)、[根姿态变化分布](analysis/root_rotation.csv)。端点平面速度箱 0、1、2、3 依次为 [0,0.1)、[0.1,0.5)、[0.5,1)、[1,∞) m/s；根姿态角按度统计。',
                '- [每个身体每个 h 的供体库和逐查询搜索结果索引](analysis/counts_index.csv)、[查询抽样表和校验指纹](query_manifest.json)、[精确筛选与枚举复核](audit.json)。逐查询计数文件包含三个尺度下的不同供体数 N、窗口数 M、各阶段计数、整个入口分母与匹配见证。查询原轨迹、起点和终点由抽样表索引定位。',
                '- [供体片段示例](analysis/example_donors.csv)给出查询与供体的原轨迹号、起点、步数、绝对行号和位移。对各身体、h 和容差，分别取异轨命中、仅同轨非重叠才命中、仅重叠才命中、起点相隔至少 4 m 的最小合格查询 ID。示例用于追溯，所有命中均进入统计。', 
                '- 逐查询账本保存三种尺度和三种来源的 N、M、入口分母、抽样及原始行信息。尺度顺序依次为 0.5、1、2，来源顺序依次为 other、nonoverlap、all。参见 [Point](analysis/point_query_ledger.npz)、[Ant](analysis/ant_query_ledger.npz)、[Humanoid](analysis/humanoid_query_ledger.npz)。',
                '- 逐 h 分布保留全库有符号网格的原始窗口数，逐块分布保存各 h 内归一后等权合并的概率。h 偏移表按 1–100 排列。参见 [Point 位移](analysis/point_displacement.npz)、[Ant 位移](analysis/ant_displacement.npz)、[Humanoid 位移](analysis/humanoid_displacement.npz)。','',
                '结果描述同身体、同控制步数、允许 XY 平移且两个端点同时匹配的实录库存。供体可来自不同位置。两端相合的窗口仍可有不同的中间动作、运动路径、墙体和接触条件。对于后续接缝 Aᵢ → Bⱼ，供体 C 可来自 A、B 或第三条轨迹，应分别登记来源并核对与前缀、后缀动作区间的重叠。本轮每个查询仅有一个源轨迹，其他轨迹均按异轨供体计数。实际拼接处的动力学可行率以及策略收益需单独检验。本次仅分析原始离线数据，训练更新、模拟器回合和写入增强数据均为零。',''])
    tmp=root/'FINDINGS.md.tmp';tmp.write_text('\n'.join(doc));tmp.replace(root/'FINDINGS.md')


def report(root):
    root=Path(root).resolve()
    dest=root/'analysis';dest.mkdir(exist_ok=True)
    keys=('recurrence','donor_support','paired_gains','frequencies','motion','stages','endpoint_speeds','root_rotation',
          'counts_index','equal_seconds','example_donors','block_main')
    tables={k:[] for k in keys}; distributions={}
    for body in BODIES:
        q,a,hist,index,examples=load_rows(root,body)
        tables['example_donors'].extend(examples)
        sec=read(root/'inputs'/body/'summary.json')['step_seconds']
        weights,reps=design(q,a['N'],body)
        tables['counts_index'].extend(index)
        windows=a['M'][:,:,0]
        eligible=a['candidate_windows'][:,None]; entry=a['entry_M']
        np.savez_compressed(dest/f'{body}_query_ledger.npz',**q,N=a['N'],M=a['M'],stage_N=a['stage_N'],
             stage_M=a['stage_M'],distant=a['distant'],
             other_windows=windows,eligible_other_windows=eligible[:,0],entry_other_windows=entry,
             distinct_other=a['N'][:,:,0],eligible_other_ids=a['candidates'],frequency=windows/eligible,
             entry_conditional=np.divide(windows,entry,out=np.full_like(entry,np.nan,dtype=float),where=entry!=0),
             donor_fraction=a['N'][:,:,0]/a['candidates'][:,None])
        distributions[body]=donor_distribution(dest,body,hist)
        for lo,hi in [(h,h) for h in range(1,101)]+list(BLOCKS)+[(1,100)]:
            ix=np.flatnonzero((q['h']>=lo)&(q['h']<=hi))
            boot=reps[lo-1] if lo==hi else reps[lo-1:hi].mean(axis=0)
            summarize_group(tables,body,lo,hi,q,a,ix,weights,boot,index,sec)
        for seconds in (.1,.5,1.,2.,2.5):
            h=round(seconds/sec)
            for kappa in KAPPAS:
                fr=lookup(tables['frequencies'],body=body,h_min=h,h_max=h,kappa=kappa)
                rr=lookup(tables['recurrence'],body=body,h_min=h,h_max=h,k=1,kappa=kappa,mode='other')
                tables['equal_seconds'].append(dict(body=body,seconds=seconds,h=h,kappa=kappa,raw_hits=rr['raw_hits'],
                    queries=rr['queries'],query_episodes=rr['query_episodes'],rate=rr['rate'],ci_lo=rr['ci_lo'],ci_hi=rr['ci_hi'],
                    donor_fraction=fr['other_donor_fraction_mean'],expected_hit_m0=fr['mean_m0_hit']))
    rates={(r['body'],r['h_min'],r['h_max'],r['mode'],r['kappa'],r['k']):r for r in tables['recurrence']}
    for k in tables['donor_support']:
        if k['group']!='block': continue
        compact=dict(k)
        for threshold in KS:
            rate=rates[k['body'],k['h_min'],k['h_max'],k['mode'],k['kappa'],threshold]
            for field in ('raw_hits','rate','ci_lo','ci_hi'):
                compact[f'{field}_N_ge_{threshold}']=rate[field]
        tables['block_main'].append(compact)
    for name,rows in tables.items():write_table(dest/(name+'.csv'),rows)
    plot_support(dest,distributions)
    write_findings(root,tables)
    summary=dict(principal=[r for r in tables['recurrence'] if r['mode']=='other' and r['kappa']==1 and r['k']==1 and r['group'] in ('block','all_h')],
                 query_bootstrap_replicates=2000,input_count_files=len(tables['counts_index']),report='FINDINGS.md')
    write(dest/'summary.json',summary)
    return summary

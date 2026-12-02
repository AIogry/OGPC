"""Independent checks, paired contrasts and interpretation of the stitch action study."""
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from impls.runtime.artifacts import read, sha, stamp, use_local_diagnostics, write
from impls.legacy.utils.stitch_routes import StitchGraph
from impls.data.episodes import episode_layout, map_observations, statistics


def audit_inputs(root,cfg):
    root=Path(root);folder=root/'inputs';protocol=read(root/'protocol.json');graph=StitchGraph(root)
    file=protocol['dataset_identity']['train'];assert sha(file['path'])==file['sha256']
    with np.load(file['path']) as z:obs=z['observations'].astype(np.float32);term=z['terminals'].astype(bool)
    _,ends,episode=episode_layout(term);nodes=map_observations(obs,graph.bins,.5);size=len(graph.nodes)
    with np.load(root/'data_graph/graph.npz') as z:
        assert np.array_equal(graph.nodes,obs[z['representative_indices']]);ids=np.flatnonzero(~term)
        src=nodes[ids];dst=nodes[ids+1];t=src!=dst
        codes,counts=np.unique(src[t].astype(np.int64)*size+dst[t],return_counts=True)
        assert np.array_equal(codes,z['edge_from']*size+z['edge_to']) and np.array_equal(counts,z['edge_observations'])
        forward=csr_matrix((z['edge_cost'].astype(np.float64),(z['edge_from'],z['edge_to'])),shape=(size,size))
    summary=read(folder/'summary.json');cache=read(folder/'cache_plan.json');results={};pairs=[]
    with np.load(folder/'normalization.npz') as z:
        assert np.array_equal(z['offset'],obs.mean(0)) and np.array_equal(z['scale'],obs.std(0).clip(1.))
    for k,h in cache['files'].items():assert sha(folder/k)==h
    for split,seed,n in [('train',1682,500000),('validation',1683,20000)]:
        p=folder/(split+'.npz');assert sha(p)==summary['splits'][split]['sha256']
        with np.load(p) as z:q=dict(z)
        si=q['start'];sg=q['same_goal'];mg=q['mixed_goal'];i=nodes[si];j=nodes[mg]
        assert len(si)==n and not term[si].any() and np.array_equal(episode[si],q['start_episode'])
        assert np.all((sg>si)&(sg<=ends[episode[si]])) and np.array_equal(episode[sg],q['same_goal_episode'])
        cross=q['replaced'];assert np.array_equal(cross,episode[si]!=episode[mg]) and q['requested_cross'].sum()==n//2
        assert np.array_equal(mg[~cross],sg[~cross]) and np.array_equal(episode[mg],q['mixed_goal_episode'])
        assert np.all(graph.distance[j[cross],i[cross]]>=8.) and np.all(np.linalg.norm(graph.nodes[j[cross]]-obs[si[cross]],axis=1)>2.)
        pair=np.union1d(si*len(obs)+sg,si*len(obs)+mg);pairs.append(pair)
        for arm,gi in [('same',sg),('mixed',mg)]:assert np.array_equal(q[arm+'_graph_distance'],graph.distance[nodes[gi],i])
        near=q['mixed_local_near'];far=~near; global_u=q['mixed_global_xy'];local_u=q['mixed_local_xy'];delta=np.linalg.norm(obs[si].astype(np.float64)-graph.nodes[i],axis=1)
        assert np.array_equal(near,graph.distance[j,i]<=4.+delta+graph.max_edge+1e-5) and np.array_equal(global_u[near],local_u[near])
        for tag in ['mixed_global','mixed_local']:
            mask=far&~q[tag+'_fallback'];v=q[tag+'_node'][mask];d=graph.distance[v,i[mask]]
            assert np.all((v!=i[mask])&(d>=4-delta[mask]-1e-5)&(d<=4+delta[mask]+graph.max_edge+1e-5))
        # Recompute actual forward *bounded* shortest paths independently for far queries, without consulting target distance.
        rng=np.random.default_rng(seed);indices=rng.choice(np.flatnonzero(far),size=1024,replace=False)
        for k in indices:
            radius=4.+delta[k]+graph.max_edge
            d=dijkstra(forward,directed=True,indices=int(i[k]),limit=radius+1e-5)
            cand=np.flatnonzero((np.arange(size)!=i[k]) & np.isfinite(d)&(d>=4.-delta[k]-1e-5))
            if not len(cand):assert q['mixed_local_fallback'][k];continue
            goal_dist=np.sum((graph.nodes[cand].astype(np.float64)-obs[mg[k]])**2,axis=1)
            v=cand[np.lexsort((cand,np.abs(d[cand]-4.),goal_dist))[0]];assert v==q['mixed_local_node'][k]
        separation=np.linalg.norm(local_u-global_u,axis=1);vec1=global_u-obs[si];vec2=local_u-obs[si];moving=far&(np.linalg.norm(vec1,axis=1)>1)&(np.linalg.norm(vec2,axis=1)>1)
        results[split]={'rows':n,'checked_far_local_by_independent_bounded_solver':len(indices),'accepted_cross':int(cross.sum()),
            'within_1m_of_final':{key:float(np.mean(q[key+'_euclidean_distance']<=1.)) for key in ('same','mixed')},
            'far_landmark_separation_m':statistics(separation[far]),'far_changed_over_1m_fraction':float((separation[far]>1.).mean()),
            'far_both_over_1m_rows':int(moving.sum()),'far_opposing_over_90deg_fraction':float((np.sum(vec1[moving]*vec2[moving],axis=1)<0).mean())}
    overlap=np.intersect1d(*pairs,assume_unique=True);assert len(overlap)==0
    write(root/'analysis/input_audit.json',{'at':stamp(),'passed':True,'train_files':protocol['dataset_identity'],
        'edges_exactly_reconstructed_from_nonterminal_observations':forward.nnz,'nodes':size,'actual_representatives_verified':True,
        'exact_index_pair_overlap':len(overlap),'queries':results,'checked_unique_teacher_inputs':cache['unique_state_landmark_queries']})
    print('Independent input, graph and matching audit passed.',flush=True)


def audit_rollout(folder,cohort,kind):
    rows=read(folder/'records.json');summary=read(folder/'summary.json');protocol=read(folder/'protocol.json')
    assert sha(folder/'records.json')==summary['records_sha256'] and sha(folder/'trajectories.npz')==summary['trajectories_sha256']
    assert len(rows)==len(cohort)==200 and [r['task'] for r in rows]==[r['task'] for r in cohort]
    with np.load(folder/'trajectories.npz') as z:
        obs=z['observations'];acts=z['actions'];oi=z['observation_offsets'];ai=z['action_offsets']
    assert len(oi)==len(ai)==201 and oi[-1]==len(obs) and ai[-1]==len(acts) and np.isfinite(obs).all() and np.isfinite(acts).all() and np.max(abs(acts))<=1.
    assert np.array_equal(np.diff(oi)-1,np.diff(ai)) and ai[-1]==summary['physical_steps']
    fcounts=None
    if kind=='exact_global':
        assert sha(folder/'commands.npz')==summary['commands_sha256']
        with np.load(folder/'commands.npz') as z: flags=z['flags'];commands=z['commands'];offsets=z['offsets']
        assert np.array_equal(offsets,ai) and len(flags)==len(commands)==len(acts)
        fcounts={'start_nearest':int((flags[:,0]==1).sum()),'goal_nearest':int((flags[:,1]==1).sum()),'start_unattached':int((flags[:,0]==2).sum()),'goal_unattached':int((flags[:,1]==2).sum()),'no_path_steps':int(flags[:,2].sum()),'fallback_steps':int(flags[:,3].sum())}
        assert fcounts==summary['attachment_counts'] and np.array_equal((flags[:,0]==2)|(flags[:,1]==2)|(flags[:,2]>0),flags[:,3].astype(bool))
    for k,(r,c) in enumerate(zip(rows,cohort)):
        for name in ['task','episode','env_seed','actor_seed']:assert r[name]==c[name]
        assert r['paired_physics_sha256']==c['integration_sha256'] and r['goal']==c['goal'] and r['policy_goal']==c['goal']
        assert np.array_equal(np.asarray(c['initial_state'],np.float32),obs[oi[k]]) and r['steps']==ai[k+1]-ai[k] and 1<=r['steps']<=1000
        d=np.linalg.norm(obs[oi[k]+1:oi[k+1]].astype(np.float64)-c['physical_goal'],axis=1)
        # Traces are stored in float32, original success uses the simulator's doubles. Guard only rounding-width ties.
        if np.any(d[:-1]<1.-1e-5) or (r['success'] and d[-1]>1.+1e-5) or (not r['success'] and (r['steps']!=1000 or d[-1]<1.-1e-5)):
            raise ValueError(f'Trace disagrees with original goal/success at {folder}:{k}')
        if kind=='exact_global':
            ix=slice(ai[k],ai[k+1]);fallback=flags[ix,3].astype(bool)
            assert r['diagnostic']['fallback_steps']==int(fallback.sum()) and np.all(commands[ix][fallback]==np.asarray(c['goal'],np.float32))
    assert summary['successes']==sum(r['success'] for r in rows)
    return rows,summary


def paired_differences(arrays,contrasts,cfg):
    rng=np.random.default_rng(cfg['bootstrap_seed']);n=cfg['bootstrap_replicates']
    # One common draw for all models, seeds and contrasts. Five equally weighted tasks, forty physical instances each.
    indices=rng.integers(40,size=(n,5,40));out={}
    for name,reference in contrasts.items():
        diff=arrays['mixed_global']-arrays[reference];by_instance=diff.mean(0);sample=by_instance[np.arange(5)[None,:,None],indices].mean(axis=(1,2))*100
        out[name]={'comparison':'mixed_global - '+reference,'difference_pp':float(100*diff.mean()),
            'paired_interval_95_pp':np.quantile(sample,[.025,.975]),'rescued':int((diff==1).sum()),'harmed':int((diff==-1).sum()),
            'per_seed':[],'per_task':[]}
        for s in range(3):out[name]['per_seed'].append({'seed':s,'difference_pp':100*diff[s].mean(),'rescued':int((diff[s]==1).sum()),'harmed':int((diff[s]==-1).sum())})
        for t in range(5):out[name]['per_task'].append({'task':t+1,'difference_pp':100*diff[:,t].mean(),'rescued':int((diff[:,t]==1).sum()),'harmed':int((diff[:,t]==-1).sum())})
    return out


def task_diagnostics(root,cfg,all_rows,diagnostics=None):
    """Posthoc geometry on a shared teacher trace. Never used to draw queries or labels."""
    from impls.legacy.evaluation.stitch_action import fixed_environment
    use_local_diagnostics()
    from diagnostics.geometry import MazeGraph
    env=fixed_environment(root,cfg);maze=MazeGraph(env);env.close();graph=StitchGraph(root)
    folder=root/'evaluations/exact_global'
    with np.load(folder/'trajectories.npz') as z:
        obs=z['observations'];oi=z['observation_offsets'];ai=z['action_offsets']
    with np.load(folder/'commands.npz') as z:commands=z['commands']
    rows=all_rows['exact_global'][0];states=[];goals=[];tasks=[];by_outcome={}
    for outcome in [True,False]:
        selected=[(k,r) for k,r in enumerate(rows) if bool(r['success'])==outcome];measure=[]
        for k,r in selected:
            pos=obs[oi[k]:oi[k+1]];cmd=commands[ai[k]:ai[k+1]];a=np.arange(len(cmd));b=np.minimum(a+10,len(cmd))
            measure.append(float(np.mean(np.linalg.norm(pos[a]-cmd,axis=1)-np.linalg.norm(pos[b]-cmd,axis=1))))
        by_outcome[str(outcome)]={'episodes':len(selected),'mean_ten_step_approach_to_original_command_m':statistics(measure),
            'fallback_steps':sum(r['diagnostic']['fallback_steps'] for _,r in selected),'steps':sum(r['steps'] for _,r in selected),
            'never_left_start_cell_episodes':sum(r['never_left_start_cell'] for _,r in selected),'best_grid_distance':statistics([r['best_grid_distance'] for _,r in selected if r['best_grid_distance'] is not None])}
    for k,r in enumerate(rows):
        s=obs[oi[k]:oi[k+1]-1:25];states.append(s);goals.append(np.repeat(np.array(r['goal'])[None,:],len(s),axis=0));tasks.extend([r['task']]*len(s))
    s=np.concatenate(states);g=np.concatenate(goals);task=np.asarray(tasks);i,_=graph.attach(s);j,_=graph.attach(g)
    valid=(i>=0)&(j>=0); valid[valid]=np.isfinite(graph.distance[j[valid],i[valid]])
    sv,gv,iv,jv=s[valid],g[valid],i[valid],j[valid];u,node,_,fallback=graph.global_labels(sv,gv,iv,jv)
    loc,_,close,local_fallback=graph.local_labels(sv,gv,iv,jv,u,node,fallback)
    diff=np.linalg.norm(loc-u,axis=1);task_rows={}
    for t in range(1,6):
        use=(task[valid]==t)&~local_fallback&~close
        task_rows[t]={'sampled_points':int(np.sum(task==t)),'attached_and_connected':int(np.sum(task[valid]==t)),
            'comparable_far_points':int(use.sum()),'far_waypoints_differ_over_1m_fraction':float(np.mean(diff[use]>1.)) if use.any() else None,
            'far_waypoint_separation_m':statistics(diff[use])}
    with np.load(read(root/'protocol.json')['dataset_identity']['train']['path']) as z:raw=z['observations'].astype(np.float32)
    query_location={}; fit={}; reach=[]
    cohort=read(root/'official_cohort.json')['rows']
    reset_s=np.array([r['initial_state'] for r in cohort]);reset_g=np.array([r['goal'] for r in cohort]);si,_=graph.attach(reset_s);gi,_=graph.attach(reset_g)
    mask=(si>=0)&(gi>=0);initial_d=graph.distance[gi[mask],si[mask]];initial_d=initial_d[np.isfinite(initial_d)]
    threshold=float(np.median(initial_d)) if len(initial_d) else None
    for split in ['train','validation']:
        with np.load(root/'inputs'/(split+'.npz')) as q:
            xy=raw[q['start']]; cells=np.floor((xy+maze.offset+.5*maze.unit)/maze.unit).astype(int)
            counts={tuple(cell[::-1]):len(maze.adjacency.get(tuple(cell[::-1]),[])) for cell in np.unique(cells,axis=0)}
            junction=np.array([counts[tuple(c[::-1])]>=3 for c in cells]);query_location[split]={'junction_rows':int(junction.sum()),'rows':len(xy)}
            for which in ['same','mixed']:
                d=q[which+'_graph_distance'];long=(d>=threshold)&np.isfinite(d) if threshold is not None else np.zeros(len(d),bool)
                query_location[split][which]={'at_least_median_official_start_distance_fraction':float(long.mean()),'long_and_junction_rows':int((long&junction).sum())}
            if split=='validation':
                for arm in cfg['conditions']:
                    e=np.stack([np.load(root/'students'/f'{arm}__s{k}'/'validation_action_l2.npy') for k in cfg['student_seeds']]);d=q[arm.split('_')[0]+'_graph_distance']
                    far=d>=8.; masks={'junction':junction,'other_cells':~junction,'far_junction':far&junction,'far_other':far&~junction}
                    fit[arm]={name:{'rows':int(m.sum()),'mean_action_l2':float(e[:,m].mean()) if m.any() else None} for name,m in masks.items()}
    return {'exact_teacher_failures_and_successes':by_outcome,'shared_teacher_trace_by_task':task_rows,
        'official_initial_graph_distance_m':statistics(initial_d),'training_span_threshold_m':threshold,'query_coverage':query_location,'validation_action_error':fit,
        'definition':'Junction = a true maze cell with at least 3 free neighbors, evaluation-only diagnostic. Compare local/global commands at every 25th state on one common exact-teacher trajectory. This measures exposure, not the causal effect of changing a specific command.'}


ARM_TEXT={'native':'原 GCIVL','exact_global':'精确全图教师','same_global':'同轨迹＋全图＋动作学生','mixed_local':'跨轨迹＋局部＋动作学生','mixed_global':'跨轨迹＋全图＋动作学生'}
CONTRASTS={'跨轨迹采样':'same_global','全图选路':'mixed_local','直接动作蒸馏':'exact_global','总体效果':'native'}


def format_report(root,cfg,results,contrasts,diag,query,audit,labels,resources):
    lines=['# PointMaze-Giant-Stitch 上的 ACTION_G4','',
        '本轮在固定的 5,000 条短记录上训练一个 GCIVL 教师，并用它生成动作标签。每条记录只有 200 次有效转移。学生把当前 XY 位置和最终目标转换成二维动作。评估时，五种条件使用相同的 200 个官方起点、目标和动作随机流。','',
        '## 官方环境结果','','原策略直接追求最终目标。精确教师从每一步的新位置重新读取全图路标，再调用同一份冻结策略。三个学生的区别是训练时选什么目标、为它选哪个路标。学生部署时每步只调用一次自己的网络。','',
        '| 条件 | 实际成功数 / 回合数 | 成功率 | seed 0 / 1 / 2 | 任务 1 / 2 / 3 / 4 / 5 |','|---|---:|---:|---|---|']
    for arm,name in ARM_TEXT.items():
        r=results[arm];sp=' / '.join(f'{x:.1f}%' for x in r['per_seed_pct']) if arm in cfg['conditions'] else '共享教师一次';tp=' / '.join(f'{x:.1f}%' for x in r['per_task_pct'])
        lines.append(f"| {name} | {r['successes']} / {r['episodes']} | {r['success_pct']:.1f}% | {sp} | {tp} |")
    lines+=['','每个学生 seed 完成五个任务各 40 回合。教师和原策略各执行一次，在配对比较中与每个学生 seed 共用。每个条件、每个 seed 和每个任务的成功数见 [逐任务逐种子表](task_seed_results.csv)。','',
        '## 预先固定的四项比较','','正数表示完整动作学生在同一批问题上成功更多。区间在每个任务的 40 个回合内有放回抽样，一次抽样对所有条件和种子共享，重复 10,000 次。区间以这个 stitch 教师和这三个已训练学生种子为条件。救回表示对照失败而完整学生成功，损害表示反过来。计数分母都是 600 个模型与回合配对。','',
        '| 完整学生减去的条件 | 平均差（百分点） | 配对 95% 区间 | 救回 / 损害 | 分任务差（百分点，任务 1 至 5） |','|---|---:|---:|---:|---|']
    for name,r in contrasts.items():
        lo,hi=r['paired_interval_95_pp'];ds=' / '.join(f"{v['difference_pp']:+.1f}" for v in r['per_task'])
        lines.append(f"| {name}（{ARM_TEXT[CONTRASTS[name]]}） | {r['difference_pp']:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {r['rescued']} / {r['harmed']} | {ds} |")
    lines+=['','[配对计数、各种子和各任务](paired_differences.json)。跨轨迹采样同时改变目标跨度和覆盖。全图与局部两组的查询逐行相同。直接动作蒸馏衡量学生比实际执行的精确教师保留、增加或损失多少成功率。','',
        '## 离线训练查询与路标','','节点由 stitch 训练观测按 0.5 米分箱构成，每个代表点都来自真实观测。只用同一记录内观测到的相邻转移建有向边。图有 3,583 个节点、18,918 条边，最大边长 1.0518 米。全图读出沿最短路约 4 米处的路标。局部对照在同一距离带内选最接近目标坐标的可达节点。两个规则在本地范围已经找到目标时给出相同答案。','',
        '| 查询表 | 实际跨记录 | 同轨迹与混合的图路程 P05 / 中位 / P95（米） | 同轨迹 / 混合终点直线距离 ≤1 米 | 近目标一致 | 远目标换节点 / 路标相差 >1 米 |','|---|---:|---|---:|---:|---:|']
    for split,tag in [('train','训练'),('validation','验证')]:
        x=query['splits'][split];dist=x['query_distribution'];vals=[]
        for w in ('same','mixed'):
            q=dist[w]['graph_distance_m']['quantiles'];vals.append(' / '.join(f'{q[k]:.1f}' for k in ('p05','median','p95')))
        beyond=audit['queries'][split]['far_changed_over_1m_fraction']
        lines.append(f"| {tag} | {x['actual_cross']:,}/{x['rows']:,}（{100*x['cross_fraction']:.1f}%） | {'；'.join(vals)} | {100*dist['same']['euclidean_within_1m']:.1f}% / {100*dist['mixed']['euclidean_within_1m']:.1f}% | {100*x['near_match']:.1f}%（{x['near_count']:,} 行） | {100*x['far_changed_fraction']:.1f}% / {100*beyond:.1f}% |")
    lines+=['','| 路标（训练查询） | 从实际起点到路标的直线距离中位 / P95（米） | 对应节点间图路程中位 / P95（米） | 无路标回退行 |','|---|---:|---:|---:|']
    for arm in cfg['conditions']:
        x=query['splits']['train']['landmark_spans'][arm];a=x['euclidean_m']['quantiles'];b=x['node_graph_distance_m']['quantiles']
        lines.append(f"| {ARM_TEXT[arm]} | {a['median']:.2f} / {a['p95']:.2f} | {b['median']:.2f} / {b['p95']:.2f} | {x['fallbacks']} |")
    lines += ['',f"训练和验证两种目标表的精确索引对交集为零。验证表因撞对共重抽 {query['redrawn_validation_rows']} 行。训练及验证两组的目标采样回退分别为 {query['splits']['train']['goal_sampling_fallbacks']} 和 {query['splits']['validation']['goal_sampling_fallbacks']}。全部距离分位、回退和独立图核查见 [查询统计](../inputs/summary.json) 与 [输入核查](input_audit.json)。",'',
        '## 哪些差异能解释成绩','']
    for label in ['跨轨迹采样','全图选路']:
        r=contrasts[label];pos=[str(v['task']) for v in r['per_task'] if v['difference_pp']>0];neg=[str(v['task']) for v in r['per_task'] if v['difference_pp']<0];lines.append(f"- {label}。完整学生比对应对照相差 {r['difference_pp']:+.1f} 个百分点。改善的任务为 {', '.join(pos) or '无'}，退步的任务为 {', '.join(neg) or '无'}。")
    lines+=['',f"官方起终点的初始图路程中位数为 {diag['training_span_threshold_m']:.1f} 米。训练查询中达到这个跨度的比例，同轨迹为 {diag['query_coverage']['train']['same']['at_least_median_official_start_distance_fraction']*100:.1f}%，混合为 {diag['query_coverage']['train']['mixed']['at_least_median_official_start_distance_fraction']*100:.1f}%。这说明两种查询分布给学生提供了多少与官方任务起始跨度相当的监督。",'',
        '在同一批精确教师轨迹上，每 25 步抽一个状态，重新计算两种路标。下表只统计两个位置都能附着、全图可达且目标在局部范围外的状态。这个分析量化每个任务遇到选路分歧的机会。逐回合成功率还取决于分歧发生的时间、执行误差和后续状态。','',
        '| 官方任务 | 可比远目标状态数 | 两路标相距 >1 米 | 局部换全图的成功率差（百分点） |','|---|---:|---:|---:|']
    for t,v in diag['shared_teacher_trace_by_task'].items():
        frac=v['far_waypoints_differ_over_1m_fraction'];pct=f'{100*frac:.1f}%' if frac is not None else '无样本'
        lines.append(f"| {t} | {v['comparable_far_points']} | {pct} | {contrasts['全图选路']['per_task'][int(t)-1]['difference_pp']:+.1f} |")
    refs=results['exact_global'];rr=resources['deploy']['exact_global'][0];fc=rr['attachment_counts'];steps=rr['physical_steps'];f=diag['exact_teacher_failures_and_successes']['False'];s=diag['exact_teacher_failures_and_successes']['True']
    lines+=['',f"精确教师的成功率为 {refs['success_pct']:.1f}%，原策略为 {results['native']['success_pct']:.1f}%。共 {steps:,} 个实际控制步，起点 / 目标使用 1 米内最近代表点的比例是 {100*fc['start_nearest']/steps:.3f}% / {100*fc['goal_nearest']/steps:.3f}%。起点无法附着 {fc['start_unattached']} 步，目标无法附着 {fc['goal_unattached']} 步，两端有节点但无有向路径 {fc['no_path_steps']} 步。共 {fc['fallback_steps']} 步（{100*fc['fallback_steps']/steps:.3f}%）改为追求原目标。",'']
    if f['episodes']:
        m=f['mean_ten_step_approach_to_original_command_m']['mean'];lines.append(f"精确教师的 {f['episodes']} 个失败回合里，{f['never_left_start_cell_episodes']} 个始终留在初始迷宫格。失败回合在随后最多十步中朝当时路标平均靠近 {m:.2f} 米，期间每步仍重新规划。这个量可帮助判断指令的局部执行效果。")
    if refs['success_pct']>results['mixed_global']['success_pct']:
        v=diag['validation_action_error']['mixed_global'];coverage=diag['query_coverage']['train']['mixed'];lines+=['',f"完整学生低于精确教师。混合训练中，同时处在分岔格且具有上述长跨度的查询有 {coverage['long_and_junction_rows']:,} 行。验证集中完整学生对教师动作的平均 L2 误差，在 ≥8 米的分岔格为 {v['far_junction']['mean_action_l2']:.4f}，其他格为 {v['far_other']['mean_action_l2']:.4f}。这些量是区分跨度覆盖与局部拟合困难的诊断。"]
    lines+=['',f"直接学生相对精确教师的成功率差是 {contrasts['直接动作蒸馏']['difference_pp']:+.1f} 个百分点。该对照只改变部署方式及拟合近似；所有参照共用一个 100 万更新的 GCIVL 教师。结论的范围是同一张 giant 地图、Point 机器人和本次 stitch 数据。",'',
        '## 成本与复核','',f"GCIVL 从随机初始化完成 1,000,000 次更新。9 个动作学生各训练 30,000 次，共 270,000 次。三臂合计 {labels['logical_queries']:,} 行动作标签，同一状态与路标缓存后得到 {labels['unique_queries']:,} 个不同输入。算上尾批填充和独立一致性检查，共执行 {labels['physical_teacher_inputs_including_padding_and_parity']:,} 个教师输入。",'',
        '部署时，原策略每个实际控制步调用一次原网络。精确教师每步用当前状态查询已缓存的最短路并读出路标，再调用一次原网络。三个学生每步只执行一次学生网络。预计算的最短路表供所有目标共用。每个执行接口的实际步数、批次数和填充量见[资源账本](resources.json)。', '',
        '本轮正式回合共 2,200 个。历史账本已有编号 450–489 的任务，正式回合在训练评分前固定为每任务 490–529。训练器沿用原配方的例行监测回合和接口预检另计。', '',
        '[冻结协议](../protocol.json) · [官方回合表](../official_cohort.json) · [教师配置与哈希](../teacher/identity.json) · [逐回合结果目录](../evaluations/) · [轨迹与分岔诊断](task_diagnostics.json) · [逐项核查](completion_audit.json)']
    return '\n'.join(lines)+'\n'


def finalize(root,cfg,diagnostics=None):
    import hashlib
    from impls.legacy.utils.stitch_students import teacher_identity
    root=Path(root);folder=root/'analysis';folder.mkdir(exist_ok=True)
    protocol=read(root/'protocol.json');cohort=read(root/'official_cohort.json')['rows'];identity=teacher_identity(root,cfg)
    assert sha(root/'design.md')==protocol['design_sha256'] and sha(root/'episodes.json')==protocol['evaluation_cohort_sha256']
    assert len({(r['task'],r['episode']) for r in cohort})==200 and len({r['env_seed'] for r in cohort})==200
    assert all(len([r for r in cohort if r['task']==task])==40 for task in range(1,6))
    impl_manifest=read(root/'source_manifest.json')
    from impls.legacy.experiments.stitch_action_runner import verify_registered_source
    verify_registered_source(root, impl_manifest)
    from impls.runtime.sources import local_teacher_source
    source = local_teacher_source(protocol['teacher_source'], protocol['teacher_code_signature'])
    for rel,h in protocol['teacher_source_files'].items():assert sha(source/rel)==h
    for kind in ['native','exact_global','student']:assert read(root/'preflight'/(kind+'.json'))['passed']
    labels=read(root/'inputs/action_labels.json');audit=read(folder/'input_audit.json');q=read(root/'inputs/summary.json')
    assert audit['passed'] and labels['teacher_sha256']==identity['checkpoint_sha256'] and sha(root/'inputs/teacher_actions.npy')==labels['actions_sha256']
    with np.load(root/'inputs/action_indices.npz') as z:
        for arm in cfg['conditions']:
            assert len(z[arm])==520000 and (z[arm]>=0).all() and (z[arm]<labels['unique_queries']).all()
    expected={};starts={};total_updates=0;full_rows={};resources={'deploy':{},'teacher_training_updates':identity['updates'],
        'teacher_labels':labels,'student_training':[]};arrays={};results={};rows_csv=[]
    for seed in cfg['student_seeds']:
        stream=hashlib.sha256();rng=np.random.default_rng(cfg['sampling_seed']+seed)
        for _ in range(cfg['training_updates']):stream.update(rng.integers(cfg['training_queries'],size=cfg['batch_size']).astype(np.int64,copy=False).tobytes())
        expected[seed]=stream.hexdigest()
    for arm in ARM_TEXT:
        full_rows[arm]=[];resources['deploy'][arm]=[];ys=[]
        for seed in (cfg['student_seeds'] if arm in cfg['conditions'] else [None]):
            run=arm if seed is None else f'{arm}__s{seed}';ev=root/'evaluations'/run
            rows,summary=audit_rollout(ev,cohort,arm);ep=read(ev/'protocol.json')
            assert ep['teacher_sha256']==identity['checkpoint_sha256'] and ep['official_cohort_sha256']==sha(root/'official_cohort.json')
            full_rows[arm].append(rows);resources['deploy'][arm].append(summary)
            if seed is not None:
                st=root/'students'/run;control=read(st/'training_config.json');fit=read(st/'summary.json');cp=st/'checkpoint_30000.pkl'
                assert sha(cp)==fit['checkpoint_sha256']==ep['student_sha256'] and control['teacher_sha256']==identity['checkpoint_sha256']
                assert fit['updates']==30000 and fit['batch_row_stream_sha256']==expected[seed] and fit['common_initial_sha256']==control['initial_sha256']
                assert starts.setdefault(seed,control['initial_sha256'])==control['initial_sha256'] and control['parameter_count']==133890
                assert (control['loss'],control['optimizer'],control['learning_rate'],control['batch_size'],control['steps'],control['hidden_dims'])==('MSE','Adam',.0003,256,30000,[256,256,256])
                assert read(st/'history.json')[-1]['step']==30000 and len(np.load(st/'validation_action_l2.npy'))==20000
                assert control['normalization_sha256']==q['normalization_sha256'] and control['device'] in ('1','GPU-8c1feab3-0fcf-396d-1a2e-f12af187f066')
                total_updates+=fit['updates'];resources['student_training'].append({'arm':arm,'seed':seed,'updates':fit['updates'],
                    'elapsed_seconds':fit['elapsed_seconds'],'initial_parameter_hash':control['initial_sha256'],'batch_stream_hash':expected[seed],
                    'checkpoint_sha256':fit['checkpoint_sha256'],'teacher_sha256':control['teacher_sha256']})
            y=np.asarray([r['success'] for r in rows],int).reshape(5,40);ys.append(y)
            for task in range(5):rows_csv.append([arm,seed if seed is not None else 'shared',task+1,int(y[task].sum()),40,float(100*y[task].mean())])
        a=np.stack(ys);arrays[arm]=a
        results[arm]={'episodes':a.size,'successes':int(a.sum()),'success_pct':float(100*a.mean()),'per_task_pct':100*a.mean(axis=(0,2)),'per_seed_pct':100*a.mean(axis=(1,2))}
    assert total_updates==270000 and len(resources['student_training'])==9 and sum(v['episodes'] for v in results.values())==2200
    contrasts=paired_differences(arrays,CONTRASTS,cfg)
    for c in contrasts.values():assert np.isclose((c['rescued']-c['harmed'])/600*100,c['difference_pp'])
    diag=task_diagnostics(root,cfg,full_rows)
    def csvfile(name,headers,items):
        with (folder/name).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(headers);w.writerows(items)
    csvfile('task_seed_results.csv',['condition','student_seed','official_task','successes','episodes','success_percent'],rows_csv)
    csvfile('five_condition_results.csv',['condition','successes','episodes','success_percent'],[[a,v['successes'],v['episodes'],v['success_pct']] for a,v in results.items()])
    write(folder/'condition_results.json',results);write(folder/'paired_differences.json',contrasts);write(folder/'task_diagnostics.json',diag)
    resources['total_student_training_updates']=total_updates;resources['official_episodes']=2200
    with (root/'teacher/artifacts/eval_episodes.csv').open() as f:resources['teacher_trainer_monitor_episodes_excluded']=sum(1 for _ in csv.DictReader(f))
    write(folder/'resources.json',resources)
    report=format_report(root,cfg,results,contrasts,diag,q,audit,labels,resources)
    (folder/'FINDINGS.md').write_text(report)
    write(folder/'completion_audit.json',{'checked_at':stamp(),'passed':True,'official_episodes':2200,'physical_resets_verified_against_frozen_cohort':2200,
        'student_updates_verified':total_updates,'student_checkpoint_hashes':9,'teacher_endpoint':identity,'teacher_source_files_verified':len(protocol['teacher_source_files']),
        'source_snapshot_files_verified':len(impl_manifest),'inputs_audit_sha256':sha(folder/'input_audit.json'),
        'three_interfaces_passed':True,'matched_inits_and_minibatch_streams_by_seed':True,'physical_trace_shape_goal_and_success_check':True,
        'scope':'Offline learning uses stitch train data. Validation uses disjoint exact queries from that data. Scores come from independent official rollouts. Intervals conditional on one teacher and three student seeds.',
        'outputs':{f:sha(folder/f) for f in ['FINDINGS.md','condition_results.json','five_condition_results.csv','task_seed_results.csv','paired_differences.json','task_diagnostics.json','resources.json']}})
    print('All registered conditions complete:',[(a,v['success_pct']) for a,v in results.items()],flush=True)

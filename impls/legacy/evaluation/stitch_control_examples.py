"""Read-only post-hoc interpretation of the frozen test ledger and one illustrative validation query.
Run with the project interpreter from the repository root. No metric here is used for selection or training.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from impls.runtime.artifacts import read,sha,write
from impls.legacy.utils.stitch_routes import StitchGraph
from impls.legacy.utils.supervision_decomposition import recover_path


def derive(root, output):
    c=read(root/'official_cohort.json')['rows']; graph=StitchGraph(root)
    phys=np.stack([r['physical_goal'] for r in c]); official=np.stack([r['goal'] for r in c]);assert np.array_equal(phys,official)
    i,_=graph.attach(np.stack([r['initial_state'] for r in c]));j,_=graph.attach(official)
    finite=np.isfinite(graph.distance[j,i]); closest=np.asarray([np.linalg.norm(graph.nodes[np.isfinite(graph.distance[:,start])].astype(float)-target,axis=1).min() for start,target in zip(i,phys)])
    assert np.sum(~finite)==35
    area={'outside_target_node':int((~finite).sum()),'with_reachable_representative_in_success_region':int(((~finite)&(closest<=1.)).sum()),'min_median_max_distance_to_nearest_reachable_representative':np.quantile(closest[~finite],[0,.5,1]),'note':'Graph support only. No controller was rerun with a radius-aware goal, and cluster reachability is not physical success.'}
    edge=0;steps=0;actual=0
    for p in sorted((root/'evaluations').iterdir()):
        summary=read(p/'summary.json');assert sha(p/'trajectories.npz')==summary['trajectories_sha256']
        with np.load(p/'trajectories.npz') as x:
            obs=x['observations'];oi=x['observation_offsets']
            for k in range(len(c)):
                ds=np.linalg.norm(obs[oi[k]+1:oi[k+1]].astype(np.float64)-phys[k],axis=1);edge+=int(np.count_nonzero(abs(ds-1.)<=1e-5));steps+=len(ds);actual+=1
    assert actual==2200
    train=read(root/'protocol.json')['dataset_identity']['train']['path']
    with np.load(train) as z:obs=z['observations']
    with np.load(root/'inputs/validation.npz') as z:q=dict(z)
    s=obs[q['start']];g=obs[q['mixed_goal']];local=q['mixed_local_xy'];glob=q['mixed_global_xy'];base=np.linalg.norm(s-g,axis=1);dloc=np.linalg.norm(local-g,axis=1);dglob=np.linalg.norm(glob-g,axis=1)
    # Fixed pedagogical rule: show the first held-out cross-record example with opposite first choices and nontrivial straight-line progress / retreat.
    mask=q['replaced']&(dloc<base-1)&(dglob>base+1)&(np.sum((glob-s)*(local-s),axis=1)<0);k=int(np.flatnonzero(mask)[0]);N=read(root/'config.json')['training_queries']
    with np.load(root/'inputs/action_indices.npz') as ids:
        actions=np.load(root/'inputs/teacher_actions.npy',mmap_mode='r');a={arm:actions[ids[arm][N+k]] for arm in ('mixed_local','mixed_global')}
    example={'zero_based_validation_row':k,'eligible_illustrative_rows':int(mask.sum()),'source_record':int(q['start_episode'][k]),'goal_record':int(q['mixed_goal_episode'][k]),'s':s[k],'g':g[k],'local':local[k],'global':glob[k],'global_teacher_action':a['mixed_global'],'local_teacher_action':a['mixed_local'],'euclidean_to_goal_start_local_global_m':[base[k],dloc[k],dglob[k]],'directed_start_to_goal_m':q['mixed_graph_distance'][k]}
    source=int(q['start_node'][k]);goal=int(q['mixed_goal_node'][k]);lo=int(q['mixed_local_node'][k]);hi=int(q['mixed_global_node'][k]);path=recover_path(graph.hop[goal],source,goal);prefix=path[:np.flatnonzero(path==hi)[0]+1];lp=recover_path(graph.hop[lo],source,lo)
    def coords(p):return np.vstack((s[k],graph.nodes[p[1:]]))
    figure(graph,s[k],g[k],local[k],glob[k],coords(path),coords(lp),coords(prefix),output/'query_illustration.png')
    return {'explanatory_analysis':'Supplementary, post-hoc. Used neither for training nor to choose models.', 'official_primary_audit_sha256':sha(root/'analysis/completion_audit.json'),'goal_region_support':area,'float32_trace_check':{'physical_episodes':actual,'physical_action_steps':steps,'stored_observations_within_1e-5_m_of_success_boundary':edge},'example':example,'code_sha256':sha(__file__)}

def figure(graph,s,g,loc,glob,path,lp,gp,out):
    regular='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(regular);name=font_manager.FontProperties(fname=regular).get_name();plt.rcParams.update({'font.family':name,'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#acb6bd','xtick.color':'#64748b','ytick.color':'#64748b','axes.labelcolor':'#475569'})
    blue='#155f94';orange='#bc552d';ink='#162e43';bg='#d4dcdd';fig,(left,right)=plt.subplots(1,2,figsize=(10,5.1),gridspec_kw={'width_ratios':[1.43,1]},layout='constrained');fig.set_facecolor('#ffffff')
    for ax in (left,right):
        centers=(graph.bins+.5)*.5;ax.scatter(*centers.T,s=4,c=bg,marker='s',lw=0,zorder=0,rasterized=True);ax.set_aspect('equal');ax.set_xlabel('X（米）');ax.set_ylabel('Y（米）');ax.tick_params(length=3)
    left.plot(*np.vstack((path,g)).T,c=blue,lw=2,zorder=2);left.scatter(*s,s=46,c=ink,edgecolor='white',zorder=4);left.scatter(*g,s=170,c='#4b247e',marker='*',edgecolor='white',lw=.6,zorder=5);left.annotate('起点',s,xytext=(-27,9),textcoords='offset points',color=ink);left.annotate('终点',g,xytext=(9,-3),textcoords='offset points',color='#4b247e');left.set_title('A　训练记录组成的全图与所选路线',loc='left',fontweight='bold')
    xl=(min(loc[0],glob[0],s[0])-2,max(loc[0],glob[0],s[0])+2.5);yl=(min(loc[1],glob[1],s[1])-3,max(loc[1],glob[1],s[1])+3);left.add_patch(Rectangle((xl[0],yl[0]),xl[1]-xl[0],yl[1]-yl[0],fill=False,edgecolor='#566171',ls='--',lw=.8));left.margins(.03)
    right.plot(*lp.T,c=orange,lw=2.6,ls='--');right.plot(*gp.T,c=blue,lw=2.6);right.scatter(*s,c=ink,s=55,edgecolor='white',zorder=4);right.scatter(*loc,c=orange,marker='D',s=59,edgecolor='white',zorder=4);right.scatter(*glob,c=blue,s=70,edgecolor='white',zorder=4);right.annotate('局部路标',loc,xytext=(0,-17),textcoords='offset points',ha='center',color=orange);right.annotate('全图路标',glob,xytext=(1,9),textcoords='offset points',ha='center',color=blue);right.annotate('起点',s,xytext=(6,-14),textcoords='offset points',color=ink);right.set_xlim(xl);right.set_ylim(yl);right.set_title('B　同一起点的两种近期指令',loc='left',fontweight='bold');fig.savefig(out,dpi=160,bbox_inches='tight');plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Original Stitch run with completed evaluations')
    parser.add_argument('output', type=Path, help='Destination for the figure and JSON summary')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / 'control_examples.json', derive(args.run, args.output))


if __name__ == '__main__':
    main()

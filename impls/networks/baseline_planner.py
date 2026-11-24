"""Controlled trajectory/route supervision and continuous/discrete state readout."""
from pathlib import Path
import time
import pickle
import numpy as np
from impls.utils.baseline_support import read,write,status,sha,policy_for


def vector_route_targets(states,goals,nodes,predecessors,tree,lookahead):
    """Match the existing empirical graph command rule for many paired queries."""
    _,sn=tree.query(states);_,gn=tree.query(goals)
    cur=sn.copy();point=np.asarray(states).copy();total=np.zeros(len(states))
    out=gn.copy();active=sn!=gn;reachable=np.ones(len(states),bool)
    for _ in range(len(nodes)):
        ids=np.flatnonzero(active)
        if not len(ids):break
        nxt=predecessors[gn[ids],cur[ids]]
        bad=nxt<0
        reachable[ids[bad]]=False;active[ids[bad]]=False
        ids,nxt=ids[~bad],nxt[~bad]
        if not len(ids):continue
        total[ids]+=np.linalg.norm(nodes[nxt]-point[ids],axis=1)
        point[ids]=nodes[nxt];cur[ids]=nxt
        finished=(nxt==gn[ids])|(total[ids]>=lookahead)
        out[ids[finished]]=nxt[finished];active[ids[finished]]=False
    if active.any():raise RuntimeError('Route predecessor chain failed to end')
    return out,reachable


def prepare_queries(root):
    root=Path(root);cfg=read(root/'config.json')
    p=policy_for(root,'gcbc__pointmaze-giant-navigate-v0__s0')
    from diagnostics.empirical_graph import EmpiricalGraph
    from scipy.sparse.csgraph import dijkstra
    graph=EmpiricalGraph(root)
    data_path=Path(p.flags['dataset_dir'])/(p.record['env']+'.npz')
    with np.load(data_path) as z:obs=z['observations'];ends=np.flatnonzero(z['terminals'])
    # Full graph all-pairs predecessors are used for training labels only, never by distilled inference.
    _,pred=dijkstra(graph.reverse,directed=True,indices=np.arange(len(graph.nodes)),return_predecessors=True)
    n=cfg['planner_training_queries']+cfg['planner_validation_queries']
    rng=np.random.default_rng(cfg['sampling_seed']+321)
    idx=rng.integers(len(obs)-1,size=n);final=ends[np.searchsorted(ends,idx)]
    # Use one uniform variate for an exact convex interpolation in the native future-goal formula.
    u=rng.random(n);goal_idx=np.round(np.minimum(idx+1,final)*u+final*(1-u)).astype(int)
    train_n=cfg['planner_training_queries']
    training_pairs=set((idx[:train_n]*np.int64(len(obs))+goal_idx[:train_n]).tolist())
    validation_pairs=set()
    for i in range(train_n,n):
        key=int(idx[i])*len(obs)+int(goal_idx[i])
        while key in training_pairs or key in validation_pairs:
            idx[i]=rng.integers(len(obs)-1);end=ends[np.searchsorted(ends,idx[i])];u=rng.random()
            goal_idx[i]=round(min(idx[i]+1,end)*u+end*(1-u))
            key=int(idx[i])*len(obs)+int(goal_idx[i])
        validation_pairs.add(key)
    target_idx=np.minimum(idx+cfg['planner_label_horizon'],goal_idx)
    states=obs[idx].astype(np.float32);goals=obs[goal_idx].astype(np.float32)
    trajectory=obs[target_idx].astype(np.float32)
    _,trajectory_class=graph.tree.query(trajectory)
    route_class=[];reachable=[]
    for start in range(0,n,50000):
        a,b=vector_route_targets(states[start:start+50000],goals[start:start+50000],graph.nodes,pred,graph.tree,cfg['planner_route_lookahead'])
        route_class.append(a);reachable.append(b)
    route_class=np.concatenate(route_class);reachable=np.concatenate(reachable)
    route=graph.nodes[route_class].copy()
    # Exact final goal for paths shorter than lookahead, matching graph.command.
    _,goal_nodes=graph.tree.query(goals)
    route[route_class==goal_nodes]=goals[route_class==goal_nodes]
    out=root/'planner_data';out.mkdir(exist_ok=False)
    offset=obs.mean(0);scale=obs.std(0).clip(1.)
    np.savez_compressed(out/'queries.npz',states=states,goals=goals,trajectory=trajectory,route=route,
            trajectory_class=trajectory_class.astype(np.int32),route_class=route_class.astype(np.int32),
            nodes=graph.nodes,offset=offset,scale=scale,reachable=reachable,
            state_indices=idx,goal_indices=goal_idx)
    audit_rng=np.random.default_rng(2026);check=audit_rng.choice(n,256,replace=False);errors=[]
    for i in check:
        expected,found=graph.command(states[i],goals[i],cfg['planner_route_lookahead'])
        errors.append(float(np.max(np.abs(expected-route[i]))))
    if max(errors)>1e-5:raise ValueError(f'Vectorized route labels differ: {max(errors)}')
    write(out/'metadata.json',{'source_sha256':sha(data_path),'queries_sha256':sha(out/'queries.npz'),
         'training_queries':cfg['planner_training_queries'],'validation_queries':cfg['planner_validation_queries'],
         'train_validation_index_pairs_disjoint':not bool(training_pairs & validation_pairs),
         'reachable_fraction':reachable.mean(),'independent_graph_command_checks':len(check),'maximum_label_error':max(errors),
         'scope':'Both supervision choices share the same train-only state/goal query pairs. Trajectory targets use25 recorded actions; route targets use4m empirical graph lookahead. Output heads differ in parameter count. Held-out query pairs reuse the train state domain; transfer bank remains separate.'})
    p.env.close()


def model_class():
    import flax.linen as nn
    class Planner(nn.Module):
        hidden:tuple
        outputs:int
        @nn.compact
        def __call__(self,x):
            for width in self.hidden:x=nn.gelu(nn.Dense(width)(x))
            return nn.Dense(self.outputs)(x)
    return Planner


def planner_loss(model,params,x,y,classification,weights=None):
    """Keep the original reduction; unit weights must recover the native loss."""
    import jax.numpy as jnp
    import optax
    out=model.apply({'params':params},x)
    if classification:
        losses=optax.softmax_cross_entropy_with_integer_labels(out,y)
        return losses.mean() if weights is None else (losses*weights).mean()
    errors=(out-y)**2
    return jnp.mean(errors) if weights is None else jnp.mean(errors*weights[:,None])


def train_planner(root,variant,seed,output,steps=None,weights_path=None):
    import jax
    import jax.numpy as jnp
    import optax
    from flax.training.train_state import TrainState
    root,output=Path(root),Path(output);cfg=read(root/'config.json')
    if jax.default_backend()!='gpu':raise ValueError('Planner training must use authorized GPU')
    with np.load(root/'planner_data/queries.npz') as z:data={k:z[k] for k in z.files}
    label,head=variant.split('_');classification=head=='classification'
    model=model_class()(tuple(cfg['planner_hidden_dims']),len(data['nodes']) if classification else 2)
    params=model.init(jax.random.PRNGKey(seed),jnp.zeros((1,6)))['params']
    state=TrainState.create(apply_fn=model.apply,params=params,tx=optax.adam(cfg['planner_lr']))
    def features(s,g):
        return np.concatenate(((s-data['offset'])/data['scale'],(g-data['offset'])/data['scale'],(g-s)/data['scale']),axis=-1)
    features_all=features(data['states'],data['goals']).astype(np.float32)
    labels=data[label+'_class'] if classification else ((data[label]-data['offset'])/data['scale']).astype(np.float32)
    weights=None;weight_info=None
    if weights_path is not None:
        weights_path=Path(weights_path);weight_info=read(weights_path.with_suffix('.json'))
        if sha(weights_path)!=weight_info['sha256'] or weight_info['queries_sha256']!=sha(root/'planner_data/queries.npz'):
            raise ValueError('Planner weight input differs')
        with np.load(weights_path) as z:weights=z[label].copy()
        if len(weights)!=len(features_all) or not np.isfinite(weights).all() or np.any(weights<0):
            raise ValueError('Invalid planner weights')
    @jax.jit
    def update(st,x,y):
        def loss(params):
            return planner_loss(model,params,x,y,classification)
        loss_value,grad=jax.value_and_grad(loss)(st.params)
        return st.apply_gradients(grads=grad),loss_value
    @jax.jit
    def weighted_update(st,x,y,w):
        loss_value,grad=jax.value_and_grad(lambda params:planner_loss(model,params,x,y,classification,w))(st.params)
        return st.apply_gradients(grads=grad),loss_value
    @jax.jit
    def predict(params,x):return model.apply({'params':params},x)
    n=cfg['planner_training_queries'];rng=np.random.default_rng(cfg['sampling_seed']+seed)
    steps=steps or cfg['planner_steps'];history=[];started=time.monotonic();query_hash=__import__('hashlib').sha256()
    write(output/'protocol.json',{'variant':variant,'seed':seed,'steps':steps,'hidden':cfg['planner_hidden_dims'],
         'parameter_count':sum(x.size for x in jax.tree_util.tree_leaves(params)),
         'queries_sha256':sha(root/'planner_data/queries.npz'),'gpu_devices':[str(d) for d in jax.devices()],
         'advantage_weights':weight_info,'sampling_seed':cfg['sampling_seed']+seed,
         'scope':'New supervised planner, frozen baseline executors. All variants share queries and batches per seed. Classification has a larger head and uses actual train node coordinates at inference; no graph search at inference.'})
    for step in range(1,steps+1):
        idx=rng.integers(n,size=cfg['planner_batch_size'])
        query_hash.update(idx.astype(np.int64).tobytes())
        state,loss=update(state,features_all[idx],labels[idx]) if weights is None else weighted_update(state,features_all[idx],labels[idx],weights[idx])
        if step==1 or step%1000==0 or step==steps:
            val=float(loss)
            if not np.isfinite(val):raise FloatingPointError('Planner loss not finite')
            predictions=[]
            for at in range(n,len(features_all),512):predictions.append(np.asarray(predict(state.params,features_all[at:at+512])))
            predictions=np.concatenate(predictions)
            pred_xy=data['nodes'][predictions.argmax(-1)] if classification else predictions*data['scale']+data['offset']
            metric={'step':step,'loss':val,'heldout_mean_xy_error':np.linalg.norm(pred_xy-data[label][n:],axis=-1).mean(),
                    'seconds':time.monotonic()-started}
            if classification:metric['heldout_accuracy']=np.mean(predictions.argmax(-1)==labels[n:])
            history.append(metric);write(output/'history.json',history);status(output,'running',stage='planner_training',**metric)
    payload={'params':jax.device_get(state.params),'variant':variant,'seed':seed,'hidden':cfg['planner_hidden_dims'],
             'outputs':len(data['nodes']) if classification else 2,'offset':data['offset'],'scale':data['scale'],
             'nodes':data['nodes'],'steps':steps,'advantage_weights':weight_info}
    cp=output/'planner.pkl'
    with cp.open('xb') as f:pickle.dump(payload,f,pickle.HIGHEST_PROTOCOL)
    write(output/'planner.json',{'sha256':sha(cp),'variant':variant,'seed':seed,'steps':steps})
    write(output/'summary.json',{**history[-1],'common_query_indices_sha256':query_hash.hexdigest(),
        'advantage_weights':weight_info});status(output,'completed',stage='planner_training',steps=steps)


class PlannerController:
    def __init__(self,policy,root,checkpoint):
        if not policy.record['env'].startswith('point'):raise ValueError('Point-only planner')
        if sha(checkpoint)!=read(Path(checkpoint).with_suffix('.json'))['sha256']:raise ValueError('Planner hash mismatch')
        with Path(checkpoint).open('rb') as f:self.data=pickle.load(f)
        d=self.data;model=model_class()(tuple(d['hidden']),d['outputs'])
        self.predict=policy.jax.jit(lambda x:model.apply({'params':d['params']},x))
        self.original=policy.actions

    def actions(self,states,goals,keys,targets=None):
        d=self.data
        x=np.concatenate(((states-d['offset'])/d['scale'],(goals-d['offset'])/d['scale'],(goals-states)/d['scale']),axis=-1)
        out=np.asarray(self.predict(x))
        commands=d['nodes'][out.argmax(-1)] if d['variant'].endswith('classification') else out*d['scale']+d['offset']
        # A common final-goal handoff prevents both heads from being penalized for near-goal quantization.
        near=np.linalg.norm(goals-states,axis=-1)<=1.
        commands[near]=goals[near]
        return self.original(states,commands,keys)

"""Dense real-state probes of PointMaze action extraction and learned-model ranking."""
import numpy as np
from .common import write, status, sha256
from .geometry import MazeGraph, summarize
from .point_counterfactual import Scores, action_pool, snapshot, restore


def run(policy,output,config):
    jax=policy.jax;data=policy.load_validation();graph=MazeGraph(policy.env);scorer=Scores(policy)
    rng=np.random.default_rng(173322);queries=[]
    for task in range(1,6):
        _,info=policy.env.reset(seed=910001+task,options={'task_id':task});goal=np.asarray(info['goal'])
        possible=np.flatnonzero(~data['terminals']);rng.shuffle(possible)
        ids=[]
        for index in possible:
            if graph.distance(data['observations'][index],goal)>=3:ids.append(int(index))
            if len(ids)==512:break
        for index in ids:queries.append((task,index,goal.copy()))
    states=np.asarray([data['observations'][i] for _,i,g in queries],np.float32)
    goals=np.asarray([g for _,i,g in queries],np.float32)
    # Preserve the recorded CPU actor backend; GPU accelerates only diagnostic critic queries.
    with jax.default_device(jax.devices('cpu')[0]):
        cpu_agent=jax.device_put(policy.agent,jax.devices('cpu')[0])
        keys=np.stack([np.asarray(jax.random.PRNGKey(i)) for i in range(len(queries))])
        actor=jax.jit(lambda a,s,g,k:jax.lax.map(lambda x:a.sample_actions(x[0],x[1],seed=x[2],temperature=0.),(s,g,k)))
        native_actions=np.asarray(actor(cpu_agent,states,goals,keys))
    env=policy.env;rows=[];pools=[];model_scores=[];actual_scores=[];nxts=[]
    for n,((task,index,goal),state,native) in enumerate(zip(queries,states,native_actions)):
        env.unwrapped.set_state(data['qpos'][index].astype(float),data['qvel'][index].astype(float))
        env.unwrapped.set_goal(goal_xy=goal[:2])
        wrapper=env
        while True:
            if '_elapsed_steps' in vars(wrapper):wrapper._elapsed_steps=0
            if not hasattr(wrapper,'env'):break
            wrapper=wrapper.env
        saved,elapsed=snapshot(env);pool=action_pool(native);next_states=[];hits=[]
        for action in pool:
            restore(env,saved,elapsed)
            nxt,_,_,_,info=env.step(action);next_states.append(nxt.copy());hits.append(info['success'])
        restore(env,saved,elapsed)
        repeated,*_=env.step(pool[0]);repeat_error=np.max(np.abs(repeated-next_states[0]))
        if repeat_error>1e-10:raise ValueError('Non-reproducible counterfactual transition.')
        predicted=scorer.model(state,goal,pool);actual=scorer.next_values(next_states,goal);actual=np.where(hits,0.,actual)
        mi,ti=int(np.argmax(predicted)),int(np.argmax(actual));move=np.linalg.norm(np.asarray(next_states)-state,axis=-1)
        path=graph.path(state,goal);direction=graph.center(path[1])-state if len(path)>1 else goal-state
        pd=predicted[:,None]-predicted[None,:];td=actual[:,None]-actual[None,:]
        comparable=np.triu(np.ones(pd.shape,bool),1)&(np.abs(td)>1e-3)
        rows.append({'task':task,'index':index,'grid_distance':graph.distance(state,goal),
            'needs_euclidean_retreat':bool(np.dot(direction,goal-state)<0),
            'native_action_norm':float(np.linalg.norm(native)),
            'native_blocked_despite_mobile_alternative':bool(move[0]<1e-4 and move.max()>.05),
            'best_model_gain':float(predicted[mi]-predicted[0]),
            'model_selected_actual_value_gain':float(actual[mi]-actual[0]),
            'best_actual_value_gain':float(actual[ti]-actual[0]),
            'ranking_agreement':float(np.mean((pd*td)[comparable]>0)) if comparable.any() else None,
            'repeat_error':float(repeat_error)})
        pools.append(pool);model_scores.append(predicted);actual_scores.append(actual);nxts.append(next_states)
        if (n+1)%256==0:status(output,'running',stage='point_field',done=n+1,total=len(queries))
    np.savez_compressed(output/'queries.npz',states=states,goals=goals,action_pools=np.asarray(pools),
                         model_q=np.asarray(model_scores),true_next_state_values=np.asarray(actual_scores),
                         true_next_states=np.asarray(nxts))
    write(output/'records.json',rows)
    summary={'job':policy.record['id'],'queries':len(rows),'actor_backend':'cpu','critic_query_backend':'gpu',
      'validation_sha256':sha256(data['path']),
      'metrics':{k:summarize([r[k] for r in rows]) for k in ('best_model_gain','model_selected_actual_value_gain','best_actual_value_gain','ranking_agreement','native_action_norm')},
      'blocked_native_count':sum(r['native_blocked_despite_mobile_alternative'] for r in rows),
      'model_greedy_degrades_true_next_value_count':sum(r['model_selected_actual_value_gain'] < -1e-3 for r in rows),
      'scope':'Real heldout states, 5 official goal positions, >=3 graph cells apart. Exact simulator transitions; their scores still use a learned value. These are diagnosis probes, not a policy success-rate estimate.'}
    write(output/'summary.json',summary);status(output,'completed',stage='point_field',job=policy.record['id'])

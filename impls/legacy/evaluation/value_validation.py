"""Independent outcome labels and ranking metrics for frozen high-value tests."""
from collections import deque
import numpy as np
from impls.legacy.utils.goal_spec import reached,errors


class MapReference:
    """Privileged evaluation-only reference: grid routing + real fitted commands.

    This is not the learned planner and its rollouts are not optimal-cost labels.
    The map is used only to define a fixed common continuation and diagnostics.
    """
    def __init__(self,maze,edge_keys,commands):
        self.maze=np.asarray(maze)
        self.free=np.argwhere(self.maze==0)
        self.centers=self.free[:,::-1]*4-4
        self.commands={tuple(map(int,k)):np.asarray(v,np.float32) for k,v in zip(edge_keys,commands)}
        self.distances={}
        for source in map(tuple,self.free):
            dist={source:0};queue=deque([source])
            while queue:
                y,x=queue.popleft()
                for nxt in ((y-1,x),(y,x-1),(y,x+1),(y+1,x)):
                    if 0<=nxt[0]<self.maze.shape[0] and 0<=nxt[1]<self.maze.shape[1] and self.maze[nxt]==0 and nxt not in dist:
                        dist[nxt]=dist[y,x]+1;queue.append(nxt)
            self.distances[source]=dist

    def cell(self,state,snap=False):
        x,y=np.floor((np.asarray(state)[:2]+6)/4).astype(int)
        key=(int(y),int(x))
        if key in self.distances:return key
        if not snap:return None
        return tuple(map(int,self.free[np.argmin(np.linalg.norm(self.centers-np.asarray(state)[:2],axis=1))]))

    def distance(self,s,g):
        a,b=self.cell(s),self.cell(g)
        return self.distances.get(a,{}).get(b,np.inf)

    def command(self,s,g):
        a,b=self.cell(s,True),self.cell(g,True)
        if a==b:return np.asarray(g,np.float32)
        y,x=a;neighbors=[n for n in ((y-1,x),(y,x-1),(y,x+1),(y+1,x)) if n in self.distances]
        nxt=min(neighbors,key=lambda n:(self.distances[n].get(b,np.inf),n))
        return self.commands[(*a,*nxt)]


def rollout_reference(policy,tasks,reference,initial_commands=None,first_budget=25,
                      total_budget=2000,batch_size=32,progress=None,env_factory=None):
    """Execute optional first command, then the same frozen map continuation."""
    from impls.legacy.evaluation.goal_planning import make_env,restore_env
    env_factory=env_factory or make_env
    records=[];all_xy=[];all_actions=[]
    for offset in range(0,len(tasks),batch_size):
        chunk=tasks[offset:offset+batch_size];n=len(chunk);envs=[env_factory() for _ in chunk]
        goals=np.asarray([r['goal'] for r in chunk],np.float32)
        states=np.asarray([restore_env(e,r['initial'],r['reset_seed'],r['goal']) for e,r in zip(envs,chunk)])
        commands=np.asarray(initial_commands[offset:offset+n],np.float32).copy() if initial_commands is not None else states.copy()
        first=np.full(n,initial_commands is not None,bool);due=np.zeros(n,int);steps=np.zeros(n,int)
        done=np.linalg.norm(states[:,:2]-goals[:,:2],axis=1)<=.5;success=done.copy()
        first_steps=np.zeros(n,int);first_xy=np.zeros(n,bool);first_end=states.copy()
        paths=[[s[:2].copy()] for s in states];actions=[[] for _ in chunk]
        try:
            for _ in range(total_budget):
                localhit=np.linalg.norm(states[:,:2]-commands[:,:2],axis=1)<=.5
                finish=first&~done&((steps>=first_budget)|localhit)
                first_end[finish]=states[finish];first_steps[finish]=steps[finish];first_xy[finish]=localhit[finish]
                first[finish]=False;due[finish]=steps[finish]
                active=np.flatnonzero(~done)
                if not len(active):break
                for i in active:
                    if not first[i] and steps[i]>=due[i]:
                        commands[i]=reference.command(states[i],goals[i]);due[i]=steps[i]+25
                batch=policy.actions(states[active],commands[active])
                if not np.isfinite(batch).all():raise FloatingPointError('Reference policy produced nonfinite action.')
                terminated_flags={}
                for ii,i in enumerate(active):
                    obs,_,terminated,truncated,_=envs[i].step(batch[ii])
                    states[i]=obs;steps[i]+=1;paths[i].append(states[i,:2].copy());actions[i].append(batch[ii])
                    terminated_flags[i]=bool(terminated or truncated)
                if not np.isfinite(states).all():raise FloatingPointError('Nonfinite reference rollout state.')
                hit=(np.linalg.norm(states[:,:2]-goals[:,:2],axis=1)<=.5)&~done
                finish=first&(hit|(steps>=first_budget)|(np.linalg.norm(states[:,:2]-commands[:,:2],axis=1)<=.5))
                first_end[finish]=states[finish];first_steps[finish]=steps[finish]
                first_xy[finish]=np.linalg.norm(states[finish,:2]-commands[finish,:2],axis=1)<=.5
                first[finish]=False;due[finish]=steps[finish]
                success|=hit;done|=hit|(steps>=total_budget)
                for i,terminated in terminated_flags.items():
                    if terminated and not done[i]:raise RuntimeError('Unexpected legacy reference termination.')
            for i,row in enumerate(chunk):
                record={k:v for k,v in row.items() if k not in ('initial','goal')}
                record.update(success=bool(success[i]),steps=int(steps[i]),restricted_steps=int(steps[i]) if success[i] else total_budget,
                    first_steps=int(first_steps[i]),first_xy_hit=bool(first_xy[i]),first_endpoint=first_end[i].tolist(),
                    final_state=states[i].tolist(),final_xy_error=float(np.linalg.norm(states[i,:2]-goals[i,:2])),
                    trace_index=len(records),source='fixed_map_reference_continuation')
                records.append(record);all_xy.append(np.asarray(paths[i],np.float32));all_actions.append(np.asarray(actions[i],np.float32).reshape(-1,8))
        finally:
            for e in envs:e.close()
        if progress:progress(len(records),len(tasks))
    traces={'xy':np.concatenate(all_xy),'xy_offsets':np.cumsum([0]+[len(x) for x in all_xy]),
            'actions':np.concatenate(all_actions),'action_offsets':np.cumsum([0]+[len(x) for x in all_actions])}
    return records,traces


def local_probes(policy,tasks,commands,budget=100,batch_size=32,progress=None,env_factory=None):
    from impls.legacy.evaluation.goal_planning import make_env,restore_env
    env_factory=env_factory or make_env;records=[]
    for offset in range(0,len(tasks),batch_size):
        chunk=tasks[offset:offset+batch_size];u=np.asarray(commands[offset:offset+len(chunk)])
        envs=[env_factory() for _ in chunk];s=np.asarray([restore_env(e,r['initial'],r['reset_seed'],target) for e,r,target in zip(envs,chunk,u)])
        firstxy=np.full(len(chunk),-1,int);firstfull=firstxy.copy()
        firstxy[np.linalg.norm(s[:,:2]-u[:,:2],axis=1)<=.5]=0
        firstfull[reached(s,u)]=0;alive=firstfull<0
        try:
            for step in range(1,budget+1):
                ids=np.flatnonzero(alive)
                if not len(ids):break
                acts=policy.actions(s[ids],u[ids])
                for j,i in enumerate(ids):
                    s[i],_,terminated,truncated,_=envs[i].step(acts[j])
                    if terminated or truncated:raise RuntimeError('Unexpected local termination.')
                if not np.isfinite(s).all():raise FloatingPointError('Nonfinite local state.')
                hitxy=np.linalg.norm(s[:,:2]-u[:,:2],axis=1)<=.5
                hitfull=reached(s,u)
                firstxy[(firstxy<0)&hitxy]=step;firstfull[(firstfull<0)&hitfull]=step;alive[hitfull]=False
            for i,row in enumerate(chunk):
                records.append({k:v for k,v in row.items() if k not in ('initial','goal')}|{
                    'first_xy_step':int(firstxy[i]),'first_full_step':int(firstfull[i]),
                    'xy_hit_25':bool(0<=firstxy[i]<=25),'xy_hit_100':bool(firstxy[i]>=0),
                    'full_hit_100':bool(firstfull[i]>=0),'final_errors':errors(s[i],u[i]).tolist()})
        finally:
            for e in envs:e.close()
        if progress:progress(len(records),len(tasks))
    return records


def pair_ranking(scores,costs,valid=None,min_gap=5.,successes=None):
    """Higher score is better. Equal/near-equal realized outcomes are unlabelled."""
    scores=np.asarray(scores,float);costs=np.asarray(costs,float)
    valid=np.ones(scores.shape,bool) if valid is None else np.asarray(valid,bool)
    rows=[]
    success_rows=[None]*len(scores) if successes is None else np.asarray(successes,bool)
    for score,cost,allowed,success in zip(scores,costs,valid,success_rows):
        ids=np.flatnonzero(allowed&np.isfinite(score)&np.isfinite(cost))
        correct=ties=total=0
        for ai,a in enumerate(ids):
            for b in ids[ai+1:]:
                distinct_success=success is not None and success[a]!=success[b]
                if not distinct_success and abs(cost[a]-cost[b])<min_gap:continue
                better=(int(success[a])-int(success[b])) if distinct_success else cost[b]-cost[a]
                total+=1;product=(score[a]-score[b])*better
                correct+=int(product>0);ties+=int(product==0)
        selected=int(ids[np.argmax(score[ids])]) if len(ids) else None
        best_ids=ids[success[ids]] if success is not None and len(ids) and np.any(success[ids]) else ids
        rows.append({'comparable_pairs':total,'correct_pairs':correct,'prediction_ties':ties,
                     'pair_accuracy':(correct+.5*ties)/total if total else None,'selected':selected,
                     'selected_cost':float(cost[selected]) if selected is not None else None,
                     'best_cost':float(np.min(cost[best_ids])) if len(best_ids) else None,
                     'cost_regret':float(cost[selected]-np.min(cost[best_ids])) if selected is not None else None,
                     'selected_success':bool(success[selected]) if success is not None and selected is not None else None,
                     'oracle_success':bool(np.any(success[ids])) if success is not None and len(ids) else None,
                     'random_success':float(np.mean(success[ids])) if success is not None and len(ids) else None})
    valid_rows=[r for r in rows if r['pair_accuracy'] is not None]
    return {'queries':len(rows),'informative_queries':len(valid_rows),
            'decision_coverage':sum(r['selected'] is not None for r in rows)/len(rows) if rows else None,
            'comparable_pairs':sum(r['comparable_pairs'] for r in rows),
            'pair_accuracy':float(np.mean([r['pair_accuracy'] for r in valid_rows])) if valid_rows else None,
            'top1_success':float(np.mean([r['selected_success'] for r in rows if r['selected_success'] is not None])) if any(r['selected_success'] is not None for r in rows) else None,
            'oracle_success':float(np.mean([r['oracle_success'] for r in rows if r['oracle_success'] is not None])) if any(r['oracle_success'] is not None for r in rows) else None,
            'random_success':float(np.mean([r['random_success'] for r in rows if r['random_success'] is not None])) if any(r['random_success'] is not None for r in rows) else None,
            'top1_success_all_queries':sum(bool(r['selected_success']) for r in rows)/len(rows) if successes is not None and rows else None,
            'oracle_success_all_queries':sum(bool(r['oracle_success']) for r in rows)/len(rows) if successes is not None and rows else None,
            'random_success_all_queries':sum(r['random_success'] or 0. for r in rows)/len(rows) if successes is not None and rows else None,
            'mean_cost_regret':float(np.mean([r['cost_regret'] for r in rows if r['cost_regret'] is not None])) if any(r['cost_regret'] is not None for r in rows) else None,
            'rows':rows}


def auc(scores,labels):
    scores=np.asarray(scores);labels=np.asarray(labels,bool)
    pos=scores[labels];neg=scores[~labels]
    if not len(pos) or not len(neg):return None
    return float(np.mean((pos[:,None]>neg[None])+0.5*(pos[:,None]==neg[None])))

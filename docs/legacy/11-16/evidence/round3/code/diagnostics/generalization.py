"""Task reversal, train-data route guidance and frozen-policy portfolios."""
from pathlib import Path
import numpy as np
from .common import read,write,status
from .rollouts import run as rollout
from .empirical_graph import EmpiricalGraph


class Portfolio:
    def __init__(self,policy,root,kind,config):
        from .adapter import Policy
        rows=read(Path(root)/'inventory.json')['selected'];self.policies=[policy]
        for seed in (1,2):
            row=next(x for x in rows if x['method']==policy.method and x['env']==policy.record['env'] and x['seed']==seed)
            self.policies.append(Policy(row,platform='cpu'))
        self.kind=kind;self.config=config;self.reset([])

    def reset(self,jobs):
        self.t=0;self.positions=[];self.choices=[];self.choice=None;self.last=None

    def actions(self,states,goals,keys,targets=None):
        if targets is not None:raise ValueError('Portfolio uses unchanged final goals.')
        n=len(states)
        if self.choice is None:self.choice=np.zeros(n,int);self.last=np.zeros(n,int)
        self.positions.append(np.asarray(states[:,:2]).copy())
        if self.kind.startswith('fixed'):self.choice[:]=int(self.kind[-1])
        elif self.kind in ('periodic','fast_periodic'):
            self.choice[:]=(self.t//(1 if self.kind=='fast_periodic' else self.config['portfolio_period']))%3
        elif self.kind=='action_mean':self.choice[:]=-1
        elif self.kind=='stalled':
            window=self.config['portfolio_stall_window']
            if self.t>=window:
                motion=np.linalg.norm(states[:,:2]-self.positions[self.t-window],axis=1)
                change=(motion<self.config['portfolio_stall_displacement'])&(self.t-self.last>=self.config['portfolio_cooldown'])
                self.choice[change]=(self.choice[change]+1)%3;self.last[change]=self.t
        else:raise ValueError(self.kind)
        action=np.zeros((n,2),np.float32)
        if self.kind=='action_mean':
            action=np.mean([np.asarray(p.native(np.asarray(states,np.float32),np.asarray(goals,np.float32),keys)) for p in self.policies],axis=0)
        for index in ([] if self.kind=='action_mean' else np.unique(self.choice)):
            # Full batch retains scalar-map arithmetic; only selected entries are executed.
            candidate=np.asarray(self.policies[int(index)].native(np.asarray(states,np.float32),np.asarray(goals,np.float32),keys))
            action[self.choice==index]=candidate[self.choice==index]
        self.choices.append(self.choice.copy());self.t+=1;return action

    def episode_metadata(self,index,steps):
        used=np.asarray(self.choices)[:steps,index]
        return {'model_seed_counts':np.bincount(used[used>=0],minlength=3),'action_mean_steps':int(np.sum(used<0)),
          'switch_steps':(np.flatnonzero(np.diff(used))+1).tolist(),
          'scope':'Three independently trained checkpoints of the same method. Extra model memory and possibly inference calls; no learned selector, map, or outcome oracle.'}

    def close(self):
        for p in self.policies[1:]:p.env.close()


class GraphPolicy:
    def __init__(self,policy,graph,config,reference=False):
        self.original=policy.actions;self.graph=graph;self.config=config;self.reference=reference;self.fallback=0

    def actions(self,states,goals,keys,targets=None):
        commands=[]
        for state,goal in zip(states,goals):
            command,found=self.graph.command(state,goal,self.config['graph_lookahead'],self.reference)
            commands.append(command);self.fallback+=not found
        commands=np.asarray(commands,np.float32)
        if self.reference:return np.clip((commands-states)/.2,-1,1).astype(np.float32)
        return self.original(states,commands,keys)


def run(policy,output,config,campaign,kind,episodes=None,episode_start=0):
    if not policy.record['env'].startswith('pointmaze'):raise ValueError('New action interventions are Point-only.')
    graph=EmpiricalGraph(campaign);controller=None
    def initialize(env,state,info,job):
        original=np.asarray(state).copy();goal=np.asarray(info['goal']).copy()
        context={'reference_initial_state':original.astype(np.float32),'reference_goal':goal,
                 'forward_data_support':graph.pair(original,goal),'reverse_data_support':graph.pair(goal,original)}
        if kind in ('reverse','reverse_reference'):
            env.unwrapped.set_state(goal.copy(),np.zeros_like(env.unwrapped.data.qvel))
            env.unwrapped.set_goal(goal_xy=original[:2]);state=np.asarray(env.unwrapped.get_ob()).copy();info={**info,'goal':original.copy()}
            if not np.array_equal(np.asarray(state,np.float32),goal.astype(np.float32)):raise ValueError('Reversal reset mismatch.')
        return state,info,context
    protocol={'kind':kind,'episode_start':episode_start,'episodes_per_task':episodes or config['episodes_per_task'],
      'parameters_changed':False,'graph_sha256':graph.meta['graph_sha256'],
      'scope':'Reversal changes the task; other conditions preserve original physical task and budget. All use CPU. Map is used only for post-execution metrics, never action selection.'}
    if kind in ('fixed1','fixed2','periodic','stalled','fast_periodic','action_mean'):
        controller=Portfolio(policy,campaign,kind,config);policy.actions=controller.actions
        policy.reset_diagnostic=controller.reset;policy.episode_metadata=controller.episode_metadata
        protocol['portfolio_rules']={k:v for k,v in config.items() if k.startswith('portfolio_')}
    elif kind in ('graph_policy','graph_reference','reverse_reference'):
        controller=GraphPolicy(policy,graph,config,kind!='graph_policy');policy.actions=controller.actions
        protocol['graph_semantics']='Empirical observed-transition connectivity with 0.5m node merging; actual observed representatives. Full policy consumes a local goal >=4m along the graph path. Reference uses next-node proportional control with known Point action scale0.2.'
    elif kind!='reverse':raise ValueError(kind)
    write(output/'protocol.json',protocol)
    try:
        summary=rollout(policy,output,config,'generalization',episodes,episode_start=episode_start,initializer=initialize)
        summary.update(diagnostic=kind,episode_start=episode_start,oracle_scope='No map-based action oracle; see protocol and data_graph metadata.')
        if isinstance(controller,GraphPolicy):summary['unreachable_graph_queries_including_padding']=controller.fallback
        write(output/'summary.json',summary);status(output,'completed',stage='generalization',job=policy.record['id'])
    finally:
        if isinstance(controller,Portfolio):controller.close()

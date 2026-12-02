"""Three independent learners. No scorer affects this BC engineering baseline."""
import copy
from functools import partial
import flax
import jax
import jax.numpy as jnp
import optax
from impls.legacy.utils.flax_utils import TrainState
from impls.legacy.networks.goal_planning import LocalModel, HRMProposal, MQECritic, mrn


def gaussian_nll(mean,label):
    return .5*jnp.sum((mean-label)**2+jnp.log(2*jnp.pi),axis=-1)


def create_models(config,seed=0):
    hidden=tuple(config.get('hidden_dims',(512,512,512)))
    models={'low':LocalModel(hidden,config['feature_dim'],32),
            'proposal':HRMProposal(hidden,config['feature_dim'],config['mixer_width'],config['h_cycles'],config['l_cycles']),
            'mqe':MQECritic(hidden,config.get('mqe_latent',512),config.get('mqe_components',8))}
    states={};s=jnp.zeros((2,29));a=jnp.zeros((2,8))
    for i,(name,model) in enumerate(models.items()):
        args=(s,a,s) if name=='mqe' else (s,s)
        variables=model.init(jax.random.fold_in(jax.random.PRNGKey(seed),i),*args)
        params=flax.core.unfreeze(variables['params'])
        if name=='low':params['target_value']=copy.deepcopy(params['online_value'])
        state=TrainState.create(model,params,tx=optax.adam(config.get('learning_rate',3e-4)),
                                model_state={k:v for k,v in variables.items() if k!='params'})
        states[name]=state
    return states


def low_loss(state,batch,params):
    def value(s,u,params=state.params,target=False):
        return state(s,u,params=params,method='value',target=target)
    target_next=value(batch['next_s'],batch['g'],target=True)
    target_current=value(batch['s'],batch['g'],target=True)
    sign=jax.lax.stop_gradient(batch['r']+.99*batch['m']*target_next.min(0)-target_current.mean(0))
    target=jax.lax.stop_gradient(batch['r'][None]+.99*batch['m'][None]*target_next)
    prediction=value(batch['s'],batch['g'],params=params)
    weight=jnp.where(sign>=0,.7,.3)
    value_loss=jnp.mean(jnp.sum(weight[None]*(target-prediction)**2,axis=0))
    adv=value(batch['actor_next'],batch['u']).mean(0)-value(batch['actor_s'],batch['u']).mean(0)
    awr=jax.lax.stop_gradient(jnp.exp(jnp.minimum(3*adv,jnp.log(100.))))
    mean=state(batch['actor_s'],batch['u'],params=params,method='policy')
    actor_loss=jnp.mean(awr*gaussian_nll(mean,batch['action']))
    return value_loss+actor_loss,{'value_loss':value_loss,'actor_loss':actor_loss,
        'value_mean':prediction.mean(),'action_mse':jnp.mean((mean-batch['action'])**2),
        'awr_cap_fraction':jnp.mean(awr>=99.99)}


@jax.jit
def update_low(state,batch):
    new,metrics=state.apply_loss_fn(lambda p:low_loss(state,batch,p))
    params=dict(new.params)
    params['target_value']=jax.tree_util.tree_map(lambda p,t:.005*p+.995*t,
        state.params['online_value'],state.params['target_value'])
    return new.replace(params=params),metrics


def proposal_loss(state,batch,params):
    mean=state(batch['s'],batch['g'],params=params)
    error=(mean-batch['u'])**2
    loss=gaussian_nll(mean,batch['u']).mean()
    metrics={'bc_loss':loss,'mse':error.mean()}
    for name,a,b in [('xy',0,2),('height',2,3),('quat',3,7),('joints',7,15),
                      ('v',15,18),('omega',18,21),('joint_v',21,29)]:
        metrics['mse_'+name]=error[:,a:b].mean()
    return loss,metrics


@jax.jit
def update_proposal(state,batch):
    return state.apply_loss_fn(lambda p:proposal_loss(state,batch,p))


def mqe_terms(action_distance,target_distance,offset,invariance_distance):
    b=jax.lax.stop_gradient(target_distance)
    delta=action_distance-b
    linear=delta>5.
    divergence=jnp.where(linear,delta,
        .995**offset[None,:,None]*jnp.exp(jnp.where(linear,5.,delta))-action_distance)
    backup=.5*divergence.mean()+.5*jnp.diagonal(divergence,axis1=1,axis2=2).mean()
    inv=jnp.mean((jnp.exp(-invariance_distance)-1)**2)
    return backup+inv,{'backup_loss':backup,'invariance_loss':inv,'linear_fraction':linear.mean()}


def mqe_loss(state,batch,params):
    phi,psi,goal=state(batch['s'],batch['action'],batch['g'],params=params)
    nxt=state(batch['next_s'],params=params,method='state')
    components=state.model_def.components
    dist=mrn(phi[:,:,None],goal[:,None,:],components)
    next_dist=mrn(nxt[:,:,None],goal[:,None,:],components)
    action_dist=mrn(psi,phi,components)
    loss,metrics=mqe_terms(dist,next_dist,batch['offset'],action_dist)
    metrics.update(critic_loss=loss,distance_mean=dist.mean(),offset_mean=batch['offset'].mean())
    return loss,metrics


@jax.jit
def update_mqe(state,batch):
    return state.apply_loss_fn(lambda p:mqe_loss(state,batch,p))


@jax.jit
def local_mean(state,s,u):return state(s,u,method='policy')


@jax.jit
def proposal_mean(state,s,g):return state(s,g)


def candidate_outputs(mean,base_key,k,temperature=.1):
    """Mean plus independently keyed samples; K is a hard total budget."""
    samples=[mean]
    for index in range(1,k):
        noise=jax.random.normal(jax.random.fold_in(base_key,index),mean.shape)
        samples.append(mean+temperature*noise)
    return jnp.stack(samples,axis=0)


def scores(low_value,remaining,baseline,valid,eta=2.,rho_min=.1):
    rho=jnp.clip(1+.01*low_value,0,1)
    allowed=valid&jnp.isfinite(rho)&jnp.isfinite(remaining)&jnp.isfinite(baseline)&(rho>=rho_min)
    safe=jnp.where(allowed,rho,1.)
    q0=-remaining
    q1=(jnp.log(.995)/jnp.log(.99))*jnp.log(safe)-remaining
    q2=rho**eta*(baseline-remaining)
    return jnp.where(allowed[None],jnp.stack([q0,q1,q2]),-jnp.inf),allowed

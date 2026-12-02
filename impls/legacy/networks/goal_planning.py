"""Full-state models with separate parameter trees and shared numerical blocks."""
from typing import Sequence
import flax
import optax
from impls.legacy.utils.flax_utils import TrainState
import flax.linen as nn
import jax
import jax.numpy as jnp
from impls.legacy.networks.backbones import SequenceBackbone, ComparisonMixer
from impls.legacy.utils.networks import MLP, ensemblize


class NormalizedEncoder(nn.Module):
    hidden: tuple = (512,512,512)
    width: int = 128

    @nn.compact
    def __call__(self,x):
        z=MLP((*self.hidden,self.width),layer_norm=True)(x)
        return z/jnp.maximum(jnp.linalg.norm(z,axis=-1,keepdims=True),1e-8)*jnp.sqrt(self.width)


class LocalModel(nn.Module):
    hidden: tuple = (512,512,512)
    width: int = 128
    mixer_width: int = 32

    def setup(self):
        self.goal_encoder=NormalizedEncoder(self.hidden,self.width)
        self.state_encoder=NormalizedEncoder(self.hidden,self.width)
        twin=ensemblize(MLP,2)
        self.online_value=twin((*self.hidden,1),layer_norm=True)
        self.target_value=twin((*self.hidden,1),layer_norm=True)
        self.mixer=ComparisonMixer(3,self.width,self.mixer_width,self.mixer_width)
        self.actor_mlp=MLP(self.hidden,activate_final=True)
        self.action_head=nn.Dense(8,kernel_init=nn.initializers.variance_scaling(.01,'fan_avg','uniform'))
        self.action_query=self.param('action_query',nn.initializers.normal(.1),(1,1,self.width))

    def value(self,s,u,target=False):
        feature=self.goal_encoder(jnp.concatenate([s,u],axis=-1))
        network=self.target_value if target else self.online_value
        return network(jnp.concatenate([s,feature],axis=-1)).squeeze(-1)

    def policy(self,s,u):
        f=self.state_encoder(s);z=self.goal_encoder(jnp.concatenate([s,u],axis=-1))
        query=jnp.broadcast_to(self.action_query,(s.shape[0],1,self.width))
        tokens=jnp.concatenate([f[:,None],z[:,None],query],axis=1)
        return self.action_head(self.actor_mlp(self.mixer(tokens)[:,-1]))

    def __call__(self,s,u):
        return self.policy(s,u),self.value(s,u),self.value(s,u,target=True)


class HRMProposal(nn.Module):
    hidden: tuple = (512,512,512)
    width: int = 128
    mixer_width: int = 128
    h_cycles: int = 8
    l_cycles: int = 4

    @nn.compact
    def __call__(self,s,g):
        state=NormalizedEncoder(self.hidden,self.width,name='state_encoder')(s)
        goal=NormalizedEncoder(self.hidden,self.width,name='goal_encoder')(jnp.concatenate([s,g],axis=-1))
        query=self.param('queries',nn.initializers.normal(.1),(1,2,self.width))
        x=jnp.concatenate([state[:,None],goal[:,None],jnp.broadcast_to(query,(s.shape[0],2,self.width))],axis=1)
        _,out=SequenceBackbone(seq_len=4,num_layers=1,hidden_size=self.width,
            intermediate_size=self.mixer_width,head_dim=1,is_causal=False,
            h_cycles=self.h_cycles,l_cycles=self.l_cycles,core_type='hrm',bptt=True,
            is_mlp_mixer=True,mlp_mixer_intermediate_size=self.mixer_width,
            block_type='swiglu_rmsnorm',forward_dtype=jnp.float32,name='core')(None,x)
        hidden=MLP(self.hidden,activate_final=True,name='head_mlp')(out[:,2])
        return nn.Dense(29,kernel_init=nn.initializers.variance_scaling(.01,'fan_avg','uniform'),name='head')(hidden)


def mrn(x,y,components=8):
    """Exact distance algebra from MQE reference commit 04c2697 (incl. epsilon)."""
    dimension=x.shape[-1]
    if dimension%components:raise ValueError('Latent width must divide into MRN components.')
    a=jnp.reshape(x,(*x.shape[:-1],components,dimension//components))
    b=jnp.reshape(y,(*y.shape[:-1],components,dimension//components))
    mask=jnp.arange(dimension//components)<dimension//components//2
    delta=a-b
    asymmetric=jax.nn.relu(jnp.max(delta*mask,axis=-1))
    symmetric=jnp.linalg.norm(delta*(1-mask)+1e-8,axis=-1)
    return jnp.mean(asymmetric+symmetric,axis=-1)/jnp.sqrt(dimension)


class MQECritic(nn.Module):
    hidden: tuple = (512,512,512)
    latent: int = 512
    components: int = 8

    def setup(self):
        twin=ensemblize(MLP,2)
        self.psi=twin((*self.hidden,self.latent),layer_norm=True)
        self.phi=twin((*self.hidden,self.latent),layer_norm=True)

    def state(self,s):return self.psi(s)

    def state_action(self,s,a):return self.phi(jnp.concatenate([s,a],axis=-1))

    def distance(self,s,g):return mrn(self.psi(s),self.psi(g),self.components)

    def __call__(self,s,a,g):
        return self.state_action(s,a),self.state(s),self.state(g)


class MLPProposal(nn.Module):
    """Replace HRM reasoning with two feedforward layers; retain encoders/head.

    With the original hidden=(512, 512, 512) and width=128, this model has
    1,938,589 trainable parameters versus HRM's 1,941,533 (0.152% fewer).
    This matches model capacity and training examples, not computation: HRM
    repeatedly evaluates shared blocks while this core runs only once.
    """

    hidden: tuple = (512, 512, 512)
    width: int = 128
    core_width: int = 256

    @nn.compact
    def __call__(self, s, g):
        state = NormalizedEncoder(self.hidden, self.width, name='state_encoder')(s)
        goal = NormalizedEncoder(self.hidden, self.width, name='goal_encoder')(
            jnp.concatenate([s, g], axis=-1)
        )
        joined = jnp.concatenate([state, goal], axis=-1)
        out = MLP((self.core_width, self.width), activate_final=True, name='core')(joined)
        hidden = MLP(self.hidden, activate_final=True, name='head_mlp')(out)
        return nn.Dense(
            29,
            kernel_init=nn.initializers.variance_scaling(.01, 'fan_avg', 'uniform'),
            name='head',
        )(hidden)


def create_mlp(config, seed=0):
    """Create an independent proposal TrainState with the original proposal key.

    ``impls.legacy.agents.goal_planning.update_proposal`` and ``proposal_mean`` work unchanged.
    Matching names and PRNG key preserve the initial encoder/head parameters;
    neither these parameters nor optimizer state are shared during training.
    """
    model = MLPProposal(
        hidden=tuple(config.get('hidden_dims', (512, 512, 512))),
        width=config['feature_dim'],
        core_width=config.get('mlp_core_width', 256),
    )
    s = jnp.zeros((2, 29))
    variables = model.init(jax.random.fold_in(jax.random.PRNGKey(seed), 1), s, s)
    return TrainState.create(
        model,
        flax.core.unfreeze(variables['params']),
        tx=optax.adam(config.get('learning_rate', 3e-4)),
        model_state={key: value for key, value in variables.items() if key != 'params'},
    )

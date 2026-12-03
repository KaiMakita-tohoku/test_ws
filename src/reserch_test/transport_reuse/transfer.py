"""B: copy immutable, semantically aligned feature encoders, not action heads.

The transport input is a Dict with an explicitly generated native grasp view
and the COMPLETE transport observation. A separate trainable branch consumes
all goal/reverse/phase features. No observation dimension is cropped or padded.
"""
import copy
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


def encoder_spec(provider):
    policy=provider.model.policy
    if policy.features_extractor.__class__.__name__!='FlattenExtractor':
        raise ValueError('B feature transfer currently requires the documented native MLP grasp encoder')
    actor=policy.mlp_extractor.policy_net;critic=policy.mlp_extractor.value_net
    for network in (actor,critic):
        if not isinstance(network,nn.Sequential) or any(not isinstance(layer,(nn.Linear,nn.Tanh)) for layer in network):
            raise ValueError('Unsupported grasp encoder; do not approximate it by padding or truncation')
    def layers(net):return [(layer.in_features,layer.out_features) for layer in net if isinstance(layer,nn.Linear)]
    if layers(actor)[0][0]!=86 or layers(critic)[0][0]!=86:raise ValueError('Unexpected native feature dimensions')
    return {'actor_layers':layers(actor),'critic_layers':layers(critic),
        'actor_state':{k:v.detach().cpu().clone() for k,v in actor.state_dict().items()},
        'critic_state':{k:v.detach().cpu().clone() for k,v in critic.state_dict().items()},
        'normalization':provider.normalization()}


def make_encoder(layers,state):
    modules=[]
    for incoming,outgoing in layers:modules.extend((nn.Linear(incoming,outgoing),nn.Tanh()))
    result=nn.Sequential(*modules);result.load_state_dict(state,strict=True)
    for parameter in result.parameters():parameter.requires_grad_(False)
    return result


class FrozenGraspFeatures(BaseFeaturesExtractor):
    def __init__(self,observation_space,spec):
        if set(observation_space.spaces)!=set(('grasp','transport')):raise ValueError('B requires the explicit dual-observation interface')
        if observation_space['grasp'].shape!=(86,) or observation_space['transport'].shape!=(96,):raise ValueError('Incompatible semantic feature spaces')
        dim=spec['actor_layers'][-1][1]+spec['critic_layers'][-1][1]+64
        super().__init__(observation_space,features_dim=dim)
        self.actor_encoder=make_encoder(spec['actor_layers'],spec['actor_state'])
        self.critic_encoder=make_encoder(spec['critic_layers'],spec['critic_state'])
        self.transport_encoder=nn.Sequential(nn.Linear(96,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        normalization=spec['normalization'];self.normalize=normalization['enabled']
        self.epsilon=float(normalization.get('epsilon',1e-8));self.clip=float(normalization.get('clip',10.))
        self.register_buffer('obs_mean',torch.as_tensor(normalization.get('mean',np.zeros(86)),dtype=torch.float64))
        self.register_buffer('obs_var',torch.as_tensor(normalization.get('var',np.ones(86)),dtype=torch.float64))

    def forward(self,observations):
        native=observations['grasp']
        if self.normalize:native=((native.double()-self.obs_mean)/torch.sqrt(self.obs_var+self.epsilon)).clamp(-self.clip,self.clip).float()
        with torch.no_grad():actor=self.actor_encoder(native);critic=self.critic_encoder(native)
        auxiliary=self.transport_encoder(observations['transport'])
        return torch.cat((actor,critic,auxiliary),-1)

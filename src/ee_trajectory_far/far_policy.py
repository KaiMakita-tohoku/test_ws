"""D3: one policy, two heads. The candidate c (grasp pose, D3-B also entry speed, exit direction, exit speed) is sampled first, the local
future state (the 9 actions of D2-A) is sampled given that c:

    log p(a | o) = log N(c; mu_c(o), s_c) + log N(l; mu_l(o, c), s_l),   a = (l, c)

RSL-RL evaluates a stored action in two calls: forward(obs) and get_output_log_prob(actions). forward() draws a new c, which would give the
mean of l for a candidate that was never used; get_output_log_prob() therefore computes the distribution again from the stored c.
KL, entropy and the stored parameters are read after that call and belong to the stored candidate as well."""
import torch
import torch.nn as nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP

LOCAL = 9


class CandidateActor(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, hidden_dims=(512, 256, 128), activation='elu', obs_normalization=False, distribution_cfg=None):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg)
        f, self.nc = hidden_dims[-1], output_dim - LOCAL
        self.mlp = nn.Sequential(MLP(self._get_latent_dim(), f, hidden_dims[:-1], activation), nn.ELU())      # shared features
        self.head_c, self.head_l = nn.Linear(f, self.nc), MLP(f + self.nc, LOCAL, [f], activation)
        self.replace = None                                                 # diagnosis: function c -> c used by the local head

    def _local(self, h, c):
        return self.head_l(torch.cat((h, c if self.replace is None else self.replace(c)), -1))

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        h = self.h = self.mlp(self.get_latent(obs, masks, hidden_state))
        mc = self.head_c(h)
        if not stochastic_output:
            return torch.cat((self._local(h, mc), mc), -1)
        s = torch.exp(self.distribution.log_std_param)
        c = (mc + s[LOCAL:] * torch.randn_like(mc)).detach()
        self.distribution.update(torch.cat((self._local(h, c), mc), -1))
        a = self.distribution.sample()
        return torch.cat((a[:, :LOCAL], c), -1)

    def get_output_log_prob(self, outputs):
        c = outputs[:, LOCAL:]                                              # the stored candidate, never a new one
        self.distribution.update(torch.cat((self._local(self.h, c), self.head_c(self.h)), -1))
        return self.distribution.log_prob(outputs)

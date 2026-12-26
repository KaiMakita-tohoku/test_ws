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


class LocalHead(nn.Module):
    """Local plan from (features, candidate). The linear part is the output layer of D2-A, so a D2-A policy can be carried over unchanged."""

    def __init__(self, f, nc, activation):
        super().__init__()
        self.f, self.lin, self.mlp = f, nn.Linear(f, LOCAL), MLP(f + nc, LOCAL, [f], activation)

    def forward(self, x):
        return self.lin(x[..., :self.f]) + self.mlp(x)


def from_d2a(ck, alg, std=(.5, .5, .5, .15, .5, .3, .5, .5), commit=1.):
    """Weights of D2-A -> D3-G with the same local plan and the same value: the shared layers and the output layer are copied, the inputs D3-G adds
    get weight 0, the candidate head is new (its mean: grasp in the middle, along the present yaw at 0.5 m/s and on in that
    direction, switch on). With the switch off at the start (first try, mean -0.5) it stayed unused.  Everything is trained, nothing is frozen."""
    old, new = ck['alg'], dict(actor_state_dict=alg.actor.state_dict(), critic_state_dict=alg.critic.state_dict())
    for w, d in new.items():
        for k, v in old[w].items():
            i = int(k.split('.')[1]) if k.startswith('mlp.') else None
            q = k if w[0] == 'c' or i is None else k.replace('mlp.', 'mlp.0.') if i < 6 else k.replace('mlp.6', 'head_l.lin')
            t = d[q]
            if v.shape == t.shape:
                t.copy_(v)
            elif k == 'distribution.log_std_param':
                t[:LOCAL], t[LOCAL:] = v, torch.tensor(std, device=t.device).log()
            else:                                                           # normaliser and first layer: more inputs, appended at the end
                t[..., v.shape[-1]:] = 1. if k.endswith(('_var', '_std')) else 0.
                t[..., :v.shape[-1]] = v
    a, m = new['actor_state_dict'], alg.actor.head_l.mlp
    last = len(m) - 1
    for k in (f'head_l.mlp.{last}.weight', f'head_l.mlp.{last}.bias', 'head_c.bias'):
        a[k].zero_()
    a['head_c.weight'].mul_(.01)
    a['head_c.bias'][-1] = commit
    alg.actor.load_state_dict(a)
    alg.critic.load_state_dict(new['critic_state_dict'])


class CandidateActor(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, hidden_dims=(512, 256, 128), activation='elu', obs_normalization=False, distribution_cfg=None):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg)
        f, self.nc = hidden_dims[-1], output_dim - LOCAL
        self.mlp = nn.Sequential(MLP(self._get_latent_dim(), f, hidden_dims[:-1], activation), nn.ELU())      # shared features
        self.head_c, self.head_l = nn.Linear(f, self.nc), LocalHead(f, self.nc, activation)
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

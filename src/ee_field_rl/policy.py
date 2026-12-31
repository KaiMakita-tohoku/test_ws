"""One actor, one Gaussian (actor5.Actor). The same network and first weights in V0, V1, V2; the mask says which numbers count."""
import torch

import actor5 as A

from . import config as F
from . import trajectory as T


def actor(form, inputs, seed=0):
    a = A.Actor(inputs, pitch=False, seed=seed, head='gaussian').to(F.DEV)
    a.head.use.copy_(T.used(form))
    with torch.no_grad():                                                    # numbers that no version until now used begin in the middle of their range (15 deg down, travel along the yaw), not at a random place (g3 kept its random exit pitch)
        a.head.mean.bias[[T.N_PITCH, T.N_ALPHA]] = 0.
    return a


def save(a, opt, gen, update, variant, extra=None):
    v = F.VARIANTS[variant]
    return dict(net=a.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), F=a.net[0].in_features, update=update, variant=variant, form=v['form'], field=v['field'], shared=F.G2, grip=F.GRIP, **(extra or {}))


def load(z):
    f = F.load_form(z)
    a = actor(f, z['F'])
    a.load_state_dict(z['net'])
    assert torch.equal(a.head.use, T.used(f)) and z['shared'] == F.G2, 'another form than the one the model was made with'
    return a, f

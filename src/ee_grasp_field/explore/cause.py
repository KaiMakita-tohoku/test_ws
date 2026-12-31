"""Why did the function stop getting better? (after the end of the search; judged on the monitoring trials, the final set is not used to choose anything): python -m ee_grasp_field.explore.cause RUN -> <RUN>/cause.json
The same form with a sixth and all of the trials, with twice as many knots, and a small network. The last two are gauges of what the data hold; they are not used for anything else."""
import json
import sys

import torch

from . import model as M
from .judge import at_points
from .run import LEARN, folder, read
from .space import features, load


def network(X, y, sp, steps=12000):
    torch.manual_seed(0)
    F = lambda x: torch.cat([torch.cat((features(x[k:k + 50_000], sp).to('cuda:0'), sp.unit(x[k:k + 50_000]).to('cuda:0')), 1).cpu() for k in range(0, len(x), 50_000)])
    Z = F(X)
    a, b = Z.mean(0), Z.std(0).clamp_min(1e-6)
    Z, y = ((Z - a) / b).to('cuda:0'), y.to('cuda:0')
    w = [Z.shape[1], 256, 256, 256]
    N = torch.nn.Sequential(*[l for i, o in zip(w, w[1:]) for l in (torch.nn.Linear(i, o), torch.nn.SiLU())], torch.nn.Linear(256, 1)).to('cuda:0')
    o = torch.optim.AdamW(N.parameters(), 2e-3, weight_decay=1e-3)
    s = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, total_steps=steps)
    for _ in range(steps):
        k = torch.randint(len(Z), (8192,), device='cuda:0')
        l = torch.nn.functional.binary_cross_entropy_with_logits(N(Z[k])[:, 0], y[k])
        o.zero_grad(), l.backward(), o.step(), s.step()

    @torch.no_grad()
    def f(x):
        z = ((F(x) - a) / b).to('cuda:0')
        return torch.cat([torch.sigmoid(N(q)[:, 0]) for q in z.split(200_000)])
    return f


def main(run):
    run = folder(run)
    conf = load(run / 'config.json')
    old = folder(conf['reuse'][0])
    X, y, _, _ = read(run, LEARN)
    C, R, n = read(old, ('check',)), read(old, ('region',)), load(old / 'config.json')['lanes']
    border = (torch.arange(len(C[1])) // n) % 4 >= 2
    out = dict(note=__doc__, table={})

    def judge(lab, f, learn):
        s, p = M.scores(f(C[0][border]).cpu(), C[1][border]), at_points(f, R[0], R[1], 64)['90 %']
        k = torch.randperm(len(learn[0]), generator=torch.Generator().manual_seed(1))[:200_000]
        out['table'][lab] = dict(trials=len(learn[0]), log_loss_border=s['log_loss'], auc_border=s['auc'], calibration=s['calibration_error'], log_loss_learned=M.scores(f(learn[0][k]).cpu(), learn[1][k])['log_loss'], conditions_right=p['right'], conditions_error=p['error_without_the_noise'], false_positive=p['false_positive_rate'], false_negative=p['false_negative_rate'])
        print(lab, out['table'][lab], flush=True)
    g = torch.randperm(len(X), generator=torch.Generator().manual_seed(5))
    for lab, k in (('same form, a sixth of the trials', g[:len(X) // 6]), ('same form, all', g)):
        m = M.Model(conf).fit(X[k], y[k])
        judge(lab, m, (X[k], y[k]))
    a, b = M.ONE, M.TWO
    M.ONE, M.TWO = 24, 11
    torch.cuda.empty_cache()
    m2 = M.Model(conf).fit(X, y)
    judge(f'twice the knots ({len(m2.c)} numbers)', m2, (X, y))
    M.ONE, M.TWO = a, b
    del m2
    torch.cuda.empty_cache()
    for lab, k in (('network, a sixth', g[:len(X) // 6]), ('network, all', g)):
        f = network(X[k], y[k], m.sp)
        judge(lab, f, (X[k], y[k]))
    said, got = f(R[0]).cpu().view(-1, 64).mean(1), R[1].view(-1, 64).mean(1)
    out['noise'] = dict(note='log loss that even the true rates of the 245 conditions leave', of_the_true_rates=round(float(-(got * got.clamp(1e-4).log() + (1 - got) * (1 - got).clamp(1e-4).log()).mean()), 4))
    # what the function leaves over, along every variable: is something missing that it does not look at?
    k = g[:400_000]
    r = (y[k] - m(X[k]).cpu())
    U, left = m.sp.unit(X[k]), {}
    for j, v in enumerate(m.sp.names):
        q = (U[:, j] * 12).long().clamp(0, 11)
        z = [float(r[q == t].mean()) for t in range(12) if int((q == t).sum()) > 500]
        left[v] = round(100 * max(abs(t) for t in z), 2)
    out['largest_mean_left_over_in_points'] = left
    # loss on the monitoring trials if a variable is not known (put to the usual value)
    usual = dict(edge=0., depth=.15, m=.11, mu_f=.7, mu_t=.6, torque=1.3, delay=.01, close=.4, h=.09, d=.04, v=1., vz=0., clear=.02, side=0., pitch=20., al=0.)
    L = lambda x: M.scores(m(x).cpu(), C[1][border])['log_loss']
    base, cost = L(C[0][border]), {}
    for v, t in usual.items():
        x = C[0][border].clone()
        x[:, m.sp.i[v]] = t
        cost[v] = round(L(x) - base, 4)
    out['more_loss_if_not_known'] = dict(sorted(cost.items(), key=lambda t: -t[1]))
    json.dump(out, open(run / 'cause.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ('note', 'table')}))


if __name__ == '__main__':
    main(sys.argv[1])

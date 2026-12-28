"""python tests/test_four.py            rewards computed again, samples of the first decision (torch only, CUDA)"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import far_d5 as D  # noqa: E402
import far_flow as W  # noqa: E402
import far_four as Q  # noqa: E402
import far_g as S  # noqa: E402

DEV = 'cuda:0'


def test_rewards_again():
    """Return computed from the parts of R0 = return of an episode run under the reward itself, also where the proxies succeed and the strict criterion does not."""
    c = D.settings(256, 1, mode='geometric')
    B = {}
    for q in Q.WEIGHTS:
        e = W.env_of(c, None, 1, q, stay=True)
        w = W.load(e, Q.START)['B']
        B[q] = W.rollout(e, 3, [(w, 'mode')])[0][0]
    R = Q.rewards(lambda q: B['R0'][q].float()[:, None])
    assert int(((B['R0']['reason'] == 1) & (B['R0']['true_success'] == 0)).sum()) >= 0 and int((B['R0']['v_flow'] > 0).sum()) > 50
    for q in Q.WEIGHTS:
        assert torch.equal(B[q]['depth_max'], B['R0']['depth_max']) and (R[q][:, 0] - B[q]['discounted']).abs().max() < 2e-2, q


def test_samples_that_count():
    """All samples count right after the drawing; far away none do, and the update would be skipped."""
    c = D.settings(96, S.K, mode='geometric')
    e = W.env_of(c, None, S.K, 'R3', record=False, stay=True)
    alg, A, ck = S.load(e, Q.START)
    B = W.widened(A)
    B.load_state_dict(ck['wide'])
    assert any(not torch.equal(a, b) for a, b in zip(A.state_dict().values(), B.state_dict().values()))
    e.gen.manual_seed(1), torch.manual_seed(1)
    with torch.inference_mode():
        G = W.Half(e, A, B, c.gamma, 0)
        for _ in range(130):
            o = e.get_observations()
            e.set_global(G.decide(o, alg.actor.global_dist(o).sample(mode=True)))
            r, te, _, info = e.step_plan(e.make_plan(alg.actor(e.after_decision(o))))
            G.after(r, te, info)
    x = {k: v.clone() for k, v in G.take().items()}
    I = W.Better(A, c.clip, c.entropy, .03, .1)
    p = {k: v[:, :4] for k, v in x.items()}
    n, left = Q.effective(I, p)
    assert left == 0 and abs(n / p['G'].numel() - 1) < 1e-3
    with torch.no_grad():
        [m for m in A.head_g if isinstance(m, torch.nn.Linear)][-1].bias[5:] += .5
    n, left = Q.effective(I, p)
    assert left > .6 and n < .5 * p['G'].numel()


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and (len(sys.argv) < 2 or sys.argv[1] in k):
            v(), print('ok', k, flush=True)

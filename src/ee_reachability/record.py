"""Runs saved policies again (no training) and keeps the whole motion at 100 Hz. python record.py R3 B3 D3G D4 E3   -> cache/motion_<name>.pt (not in git)

The common 2,048 starts (L4, F1, seed 80000, 2,048 lanes, sizes of seed 0). Kept per episode: reference and simulated motion of the TCP (x, y, z, yaw: position, speed, acceleration; jerk of the reference), fingers, beam, state of the
gripper, true hold, object, the scene (table, object, exit) and the statistics of far_eval."""
import json
import math
import sys
import time

import torch

from model import HERE

FAR = HERE.parent / 'ee_trajectory_far'
sys.path.insert(1, str(FAR))
KEEP = ('p', 'v', 'a', 'pref', 'vref', 'aref', 'jref', 'q', 'ir', 'state', 'obj', 'held', 'live')
MODELS = dict(D3G='stage7/D3G', D4='stage9/D4/model_2.5M.pt', Q='stage9/D4/model_2.5M.pt', E3='stage9/D4/model_2.5M.pt', G2='stage12/G2/model_5M.pt', R2='stage13/R2/model.pt', R3='stage14/R3/model.pt', R4='stage14/R4/model.pt', S0='stage15/S0/model.pt', S1='stage15/S1/model.pt', **{f'S{m}_{s}': f'stage15/S{m}_{s}/model.pt' for m in (0, 1) for s in (1, 2)}, S1b='stage16/S1b/model.pt', B3=None)


def main(names):
    import far_d5 as D5
    import far_eval as FE
    import far_flow as W
    import far_g as S
    import far_train4 as F
    from far_base import Script
    from far_config import LEVELS, make, run_info
    from far_d4 import GlobalEnv
    from far_env import FarEnv
    n = 2048
    c = D5.settings(n, 1)
    back = FE.backend(c)
    key = None
    for name in names:
        t0, m = time.time(), MODELS[name]
        if name == 'B3':
            env = FarEnv(make(**{**LEVELS['L4'], 'num_envs': n, 'seed': c.seed, 'depart': 'front'}), 'cuda:0', back, record=True)
            fn = Script(env, 'B3')
        elif name == 'D3G':
            m = sorted((FAR / 'results' / m).glob('model*.pt'))[-1]
            d = F.config(num_envs=n)
            env = GlobalEnv(d, 'cuda:0', back, record=True)
            net = F.networks(env, d, 'D3G', m, 1.)[0].actor.eval()
            fn = F.act_fn(net, 'D3G')
        else:
            p = FAR / 'results' / m
            env = W.env_of(c, back, 1, stay=name in ('R2', 'R3', 'R4') or name[0] == 'S')
            w = W.load(env, p)['B'] if name[0] in 'RS' else S.frozen(*S.load(env, p)[:2])
            fn = S.blocks(env, [(w, dict(Q='Q', E3=S.e3(n, None) if name == 'E3' else None).get(name) or 'mode')], {})
        env.gen.manual_seed(FE.SEED), torch.manual_seed(0)
        start = {}

        def spy(e, fn=fn, start=start):
            if not start:
                s = e.scene
                start.update({k: s[k].clone().cpu() for k in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'region', 'edge_n', 'd', 'h', 'v_max')})
            return fn(e)
        with torch.inference_mode():
            K, rec = FE.rollout(env, spy, keep_frames=True, stop=W.STOP)
        T = {k: torch.stack([f[k].cpu() for _, F_, _ in rec for f in F_], 1) for k in KEEP}      # [lane, tick, ...]
        over = torch.stack([d_.cpu() for _, _, d_ in rec], 1).repeat_interleave(len(rec[0][1]), 1)      # steps after the end of the episode (the tail, then other scenes)
        T['live'] &= ~over
        steps = T['live'].sum(1)
        L = int(steps.max())
        T = {k: v[:, :L].clone() for k, v in T.items()}
        K = {k: v for k, v in K.items() if v.dim() <= 2}
        if key is not None:
            assert torch.equal(key, K['i_key']), 'other starts'
        key = K['i_key']
        torch.save(dict(name=name, model=str(m), run=run_info(), tick=.01, motion=T, ticks=steps, scene=start, stats=K, note='z of p: world; yaw: heading of the gripper; pref, vref, aref, jref: reference of the drive; p, v: simulated, a: filtered estimate'), HERE / f'cache/motion_{name}.pt')
        ok = K['true_success'] > 0
        print('RECORDED', name, m, 'success', round(float(ok.float().mean()), 3), 'depth', round(float(K['depth_max'][ok].mean()), 4), 'ticks', L, 'tracking error mean [mm]', round(1000 * float((T['p'][..., :3] - T['pref'][..., :3]).norm(dim=-1)[T['live']].mean()), 2), round(time.time() - t0), 's', flush=True)
        del rec, T, K, env
        torch.cuda.empty_cache()
    FE.leave()


if __name__ == '__main__':
    main(sys.argv[1:])

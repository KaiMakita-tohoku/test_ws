"""第14章の追跡：保存済みの最終評価（V8、対象物の縁が机の縁に接する配置 E1、2,048条件）から選んだ動作を、開始条件から最終評価まで計算し直す。
物理は再実行せず、保存済みの結果を読む。python trace.py  -> figures/data/trace_*.json

選び方：条件を満たす動作のうち、|α|・時間・把持速度・最低速度・距離・遠回りが中央値に近い順に並べた先頭。
  main      主評価と正常な取り込みを満たし、縁の法線から45〜135°の側から出発、|α|>15°。先頭の1542番はαが負だったので、符号の説明が簡単な2番目（α>0）の1936番
  front     同じく主評価を満たし、縁の正面（45°未満）から出発
  behind    机の裏側（135°超）から出発し、回り込んで主評価を満たす
  shortcut  把持・保持できたが、机の近道と数えられた
  failure   計画は成立したが把持できなかった"""
import sys
import torch

from common import *                                                         # noqa: F403
import guide_math as GM
from ee_field_rl import config as F, estimate as ES, final as FI, leave as LV, outline as OL, policy as PO, shortcut as SC, trajectory as T  # noqa: F401
from ee_field_rl.reward import reward
from ee_geometry_rl import geometry as GE
import train5 as T5

PICK = dict(main=1936, front=1093, behind=858, shortcut=92, failure=179, slow=3)       # slow：最低速度 0.1〜0.2 m/s、遠回り 0.8 m 未満、近道なしの把持のうち番号が最小
DEV = F.DEV


def one(s, i=0):
    return {k: v[i].detach().cpu().double().numpy() if torch.is_tensor(v) else v for k, v in s.items() if torch.is_tensor(v) and v.dim() and len(v) == len(s['top'])}


def low_of(s):
    return lambda q: float(s['low'](torch.tensor([float(q)], device=DEV, dtype=torch.float32))[0])


def run(name, i):
    part, row = divmod(i, 256)
    c = torch.load(CACHE / f'final_plans_{part}.pt', map_location='cpu', weights_only=False)['V8', 'E1']
    p = torch.load(CACHE / f'final_phys_{part}.pt', map_location='cpu', weights_only=False)['V8', 'E1']
    w = torch.load(CACHE / 'final_rows.pt', map_location='cpu', weights_only=False)
    s = T5.ready({k: v[row:row + 1] for k, v in c['scene'].items() if k != 'room'})
    n = one(s)
    actor, form = ES.load()
    with torch.no_grad():
        o = T.observe(s)
        h = actor.net(o)
        d = actor.head.dist(h)
        k, part_, x = actor.most_likely(o)
        plan = T.plans(s, k, x, form)
    mine_o, geo_o = GM.observe(n)
    q = GM.plan(n, int(k), x[0].double().cpu().numpy(), low_of(s))
    R, tk = [r[0, :q['ticks']].double().cpu().numpy() for r in plan['R']], q['ticks']
    stored = c['motion']['pref'][row, :tk].double().numpy()
    j = {a: (v[row].item() if torch.is_tensor(v) else v) for a, v in p['judged'].items()}
    S = p['series']
    judged = {a: v[row:row + 1].to(DEV) for a, v in p['judged'].items()}
    # 学習の報酬を、この動作に当てはめた値（最終評価は学習には使われていない）
    O = dict(v=S['v'][row:row + 1].to(DEV).float(), obj=S['obj'][row:row + 1].to(DEV).float(), held=S['held'][row:row + 1].to(DEV), pref=S['pref'][row:row + 1].to(DEV).float(), end=plan['ticks'])
    lv = LV.of_run(O, S['ax'][row:row + 1].to(DEV).float(), s, judged['beam'], judged['hold'])
    geo, way = GE.costs(plan, s), SC.measure(plan, OL.rectangle(s), s, whole=True)
    r, parts = reward(judged | lv, plan, geo, 0., None, 'exit', way, .2)
    f = lambda a: {u: float(v[0]) for u, v in a.items()}
    L = GM.limits(n['v_max'])
    top = {u: [float((GM.groups(R[a + 1])[:, b] / L[a, b]).max()) for a in range(3)] for b, u in enumerate(('level', 'vertical', 'yaw', 'pitch'))}
    nt, A, m = q['notes'], q['approach'], q['curve']
    N = min(tk + 60, S['p'].shape[1])
    out = dict(
        number=i, place='E1', scene={a: n[a] for a in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'd', 'h', 'm', 'region', 'edge_n', 'v_max', 'p0', 'v0', 'a0')},
        observation=dict(code=o[0], mine=mine_o, bearing=geo_o['bearing'], r=geo_o['r'], rays=geo_o['rays'], largest_difference=float(abs(o[0].double().cpu().numpy() - mine_o).max())),
        actor=dict(kind_probability=d['kind'][0].exp(), kind=int(k), mean=d['mean'][0, int(k), 0], std=d['log_std'][0, int(k), 0].exp(), x=x[0], y=q['y'], use=actor.use[int(k)].int()),
        knots=dict(P=m.P, V=m.V, A=m.A, T=m.T, t=m.t, share=m.r, notes={a: v for a, v in nt.items()}, approach=A, leaving=q['leaving'], coefficients=np.array(m.c)),
        pitch=dict(asked=q['pitch_asked'], grasp=q['pitch'].grasp, before=q['pitch'].before, behind=q['pitch'].behind, start=q['pitch'].t0, end=q['pitch'].t1),
        tg=q['tg'], ticks=tk, seconds=tk * .01, fine=bool(plan['fine'][0]), largest_share=top, jerk2=m.J,
        against_the_code=dict(largest_difference_to_plans={u: float(abs(q['R'][a] - R[a]).max()) for a, u in enumerate(('p', 'v', 'a', 'j'))}, largest_difference_to_the_stored_plan=float(abs(stored - R[0]).max()), ticks_code=int(plan['ticks'][0]), tg_code=float(plan['tg'][0])),
        judged=j | {a: float(v[0]) for a, v in lv.items()}, reward=dict(total=float(r[0]), parts=f(parts), geometry=f(geo), way=f(way)),
        final={a: bool(v[i]) for a, v in w['X']['V8', 'E1'].items()}, numbers={a: float(v[i]) for a, v in w['Y']['V8', 'E1'].items()})
    put(f'trace_{name}', out)
    hz = dict(t=.01 * np.arange(1, tk + 1), p=R[0], v=R[1], a=R[2], j=R[3])
    put(f'series_{name}', {a: np.round(v, 5) for a, v in hz.items()} | dict(real={a: np.round(S[a][row, :N].double().numpy(), 5) for a in ('p', 'v', 'q', 'obj', 'pressed')} | {a: S[a][row, :N].int() for a in ('state', 'held')}))
    print(name, i, 'obs', out['observation']['largest_difference'], out['against_the_code'], 'reward', round(out['reward']['total'], 3), 'main', out['final']['main'])


if __name__ == '__main__':
    for a, b in PICK.items():
        if len(sys.argv) > 1 and sys.argv[1] != a:
            continue
        run(a, b)

"""第7〜9章の図。python figs_c.py [名前の一部]"""
from draw import *                                                           # noqa: F403
import guide_math as GM
from matplotlib.colors import LinearSegmentedColormap

M, H = get('trace_main'), get('series_main')
S = {k: np.array(v) if isinstance(v, list) else v for k, v in M['scene'].items()}
SEQ = LinearSegmentedColormap.from_list('b', ['#f4f8fe', '#b7d3f6', '#6da7ec', '#2a78d6', '#184f95'])
COL = [BLUE, ORANGE, GREEN]
BASE = dict(pitch=15., al=0., v=1., vz=0., clear=.0115, side=0., d=.04, h=.08, m=.11, mu_f=.8, mu_t=.8, edge=0., depth=.15, close=.4, delay=.01, torque=1.3)


class Said:
    """把持成功率の関数（6,903個の数値）。V8 の報酬には使っていない。"""
    def __init__(self):
        import torch
        from ee_grasp_field.explore.model import read_json
        self.t, self.m = torch, read_json(SRC / 'ee_grasp_field/results/explore_main/function.json')

    def __call__(self, **k):
        k = {a: np.asarray(b, float) for a, b in (BASE | k).items()}
        sh = np.broadcast_shapes(*(v.shape for v in k.values()))
        X = np.stack([np.broadcast_to(k[n], sh).ravel() for n in self.m.sp.names], 1)
        return self.m(self.t.tensor(X, dtype=self.t.float32)).detach().numpy().reshape(sh)


def heat(ax, x, y, z, xl, yl, title):
    q = ax.pcolormesh(x, y, z, cmap=SEQ, vmin=0, vmax=1, shading='auto', rasterized=True)
    ax.contour(x, y, z, levels=[.5, .9], colors=[INK2, INK], linewidths=[.7, 1.2])
    ax.set(xlabel=xl, ylabel=yl, title=title)
    ax.grid(False)
    return q


def f07_maps():
    f = Said()
    al, p, v = np.linspace(-80, 80, 81), np.linspace(-20, 60, 61), np.linspace(.2, 2, 61)
    side, d = np.linspace(-45, 45, 61), np.linspace(18, 62, 61)
    vz, cl = np.linspace(-.3, .3, 61), np.linspace(0, 60, 61)
    aim = lambda a: .042 * np.sin(np.radians(a))
    fig, ax = plt.subplots(2, 3, figsize=(6.9, 4.5))
    A = {}
    g = np.meshgrid(al, side)
    A['side_alpha'] = f(al=g[0], side=g[1] / 1000)
    q = heat(ax[0, 0], al, side, A['side_alpha'], 'α [度]', '横の狙い [mm]（左が正）', '(a) 狙いと α')
    ax[0, 0].plot(al, 1000 * aim(al), color=ORANGE, lw=1.4, ls='--')
    g = np.meshgrid(al, p)
    A['pitch_alpha'] = f(al=g[0], side=aim(g[0]), pitch=g[1])
    heat(ax[0, 1], al, p, A['pitch_alpha'], 'α [度]', 'Pitch [度]', '(b) Pitch と α')
    ax[0, 1].add_patch(plt.Rectangle((-50, 0), 100, 30, fc='none', ec=ORANGE, lw=1.3, ls='--'))
    g = np.meshgrid(d, v)
    A['v_d'] = f(d=g[0] / 1000, v=g[1], al=20., side=aim(20.))
    heat(ax[0, 2], d, v, A['v_d'], '直径 [mm]', '水平速度 [m/s]', '(c) 速度と直径（α=20°）')
    ax[0, 2].add_patch(plt.Rectangle((30, .2), 20, 1.3, fc='none', ec=ORANGE, lw=1.3, ls='--'))
    g = np.meshgrid(vz, p)
    A['pitch_vz'] = f(vz=g[0], pitch=g[1])
    heat(ax[1, 0], vz, p, A['pitch_vz'], '上下の速度 [m/s]', 'Pitch [度]', '(d) Pitch と上下の速度')
    g = np.meshgrid(cl, p)
    A['pitch_clear'] = f(clear=g[0] / 1000, pitch=g[1])
    heat(ax[1, 1], cl, p, A['pitch_clear'], '最下点と天板の隙間 [mm]', 'Pitch [度]', '(e) Pitch と高さ')
    ax[1, 1].add_patch(plt.Rectangle((3, 0), 17, 30, fc='none', ec=ORANGE, lw=1.3, ls='--'))
    g = np.meshgrid(al, v)
    A['v_alpha'] = f(al=g[0], side=aim(g[0]), v=g[1])
    heat(ax[1, 2], al, v, A['v_alpha'], 'α [度]', '水平速度 [m/s]', '(f) 速度と α')
    ax[1, 2].add_patch(plt.Rectangle((-50, .2), 100, 1.3, fc='none', ec=ORANGE, lw=1.3, ls='--'))
    fig.tight_layout(rect=(0, .07, 1, 1))
    c = fig.add_axes([.3, .045, .4, .016])
    fig.colorbar(q, cax=c, orientation='horizontal', label='関数が予測する把持成功率（黒線：90 %、灰線：50 %）')
    save(fig, 'f07_maps', dict(base=BASE, alpha=al, pitch=p, v=v, side_mm=side, d_mm=d, vz=vz, clear_mm=cl, **{k: np.round(x, 3) for k, x in A.items()}))


def f07_aim():
    """狙いの中央：関数の予測（高さ・直径で平均）と、物理だけで狙いを32段階に動かした245条件。"""
    import torch
    C = SRC / 'ee_grasp_field/cache/explore/main1'
    z = torch.load(C / 'final_aim.pt', map_location='cpu', weights_only=False)
    b = torch.load(C / f'data/{z["shard"]}/000.pt', map_location='cpu', weights_only=False)
    rate, side = b['result']['success'].float().view(-1, 32, 2).mean(2).double().numpy(), z['side'].double().numpy()      # 245条件 x 32段階 x 2試行
    al = z['X'][:, list(json.load(open(SRC / 'ee_grasp_field/explore/main.json'))['variables']).index('al')].double().numpy()
    w = rate.sum(1) * (side[1] - side[0])
    mid = (rate * side).sum(1) / np.maximum(rate.sum(1), 1e-9)
    good = rate.sum(1) >= 4                                                 # analyse.measured_aim と同じ条件
    c = float((mid * np.sin(np.radians(al)))[good].sum() / (np.sin(np.radians(al)) ** 2)[good].sum())
    print('coefficient', 1000 * c, 'conditions', good.sum())
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.8))
    a = ax[0]
    t = np.linspace(-75, 75, 100)
    a.scatter(al[good], 1000 * mid[good], s=12, color=BLUE, alpha=.7, lw=0, label='物理で測った成功範囲の中央（条件ごと）')
    a.plot(t, 42 * np.sin(np.radians(t)), color=ORANGE, label='42 mm × sin α（V8 の狙い）'), a.plot(t, 38 * np.sin(np.radians(t)), color=MUTED, ls='--', lw=1.1, label='38 mm × sin α（この245条件への当てはめ）')
    a.set(xlabel='α [度]', ylabel='横の狙い [mm]（進行方向の左が正）', title='狙いの中央'), a.legend(loc='upper left', fontsize=6.6), a.set_ylim(-50, 68)
    a = ax[1]
    a.scatter(abs(al[abs(al) < 90]), 1000 * w[abs(al) < 90], s=12, color=BLUE, alpha=.7, lw=0)
    a.set(xlabel='|α| [度]', ylabel='成功率 × 刻みの合計 [mm]', title='狙いの許容幅の目安')
    fig.tight_layout()
    save(fig, 'f07_aim', dict(alpha=al, middle_mm=1000 * mid, width_mm=1000 * w, used=good, coefficient_mm=1000 * c))


def f07_why42():
    """狙いの式の幾何：対象物がグリッパの中心線を横切る深さ。"""
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.9), sharey=True)
    al = np.radians(40)
    for a, (sd, n) in zip(ax, ((0., '狙い 0（TCP が対象物の中心を通る）'), (42 * np.sin(al), '狙い 42 sin α = 27.0 mm'), (-27., '狙い −27 mm（逆側）'))):
        gripper(a, (0, 0, 0), scale=1000, lw=.8, color=INK2)
        s = np.linspace(-150, 40, 80)                                       # TCP が対象物の真横に来るまでの残りの逆符号
        x = sd * np.sin(al) - s * np.cos(al)
        y = -sd * np.cos(al) - s * np.sin(al)
        # 対象物の IR（x=12.4）への到達：円が光線に触れるところで止める
        i = x - 20 > 12.4 - 0
        a.plot(x[x > -20], y[x > -20], color=BLUE, lw=1.1, ls='--')
        for xx, al_ in ((95, .25), (42, .45), (32.4, .8)):
            yy = (xx * np.sin(al) - sd) / np.cos(al)
            a.add_patch(Circle((xx, yy), 20, fc=OBJ, ec=INK, lw=.6, alpha=al_, zorder=6))
        a.axhline(0, color=MUTED, lw=.7, ls=':'), a.plot([12.4, 12.4], [-35.9, 35.9], color=RED, ls='--', lw=1.2, zorder=7)
        a.set(xlim=(-70, 125), ylim=(-75, 125), aspect='equal', xlabel='x [mm]')
        a.set_title(n, fontsize=7.5)
    ax[0].set_ylabel('y [mm]（グリッパの左）')
    fig.suptitle('グリッパから見た対象物の動き（α = 40°、直径 40 mm、上から）', fontsize=8.5, y=1.0)
    fig.tight_layout()
    save(fig, 'f07_why42', dict(note='y(x) = (x sin α − 狙い)/cos α。狙い = 42 sin α なら x = 42 mm（爪先 37.5 mm のすぐ前）で y = 0'))


def f07_model():
    z = json.load(open(SRC / 'ee_grasp_field/results/explore_main/final.json'))
    a_ = json.load(open(SRC / 'ee_grasp_field/results/explore_main/analysis.json'))['weights']
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.6))
    a = ax[0]
    for k, c, n in (('near_the_border', BLUE, '境界の付近 31,360 試行'), ('even_over_all_ranges', ORANGE, '範囲全体で一様 31,360 試行')):
        q = np.array(z[k]['said_and_found'])
        a.plot(q[:, 0], q[:, 1], 'o-', color=c, ms=4, lw=1.2, label=n)
    a.plot([0, 1], [0, 1], color=MUTED, lw=.8), a.set(xlabel='関数の予測', ylabel='実際の成功率', title='予測と実際（学習に使っていない試行）'), a.legend()
    a = ax[1]
    n = ['al', 'pitch', 'vz', 'h', 'side', 'clear', 'd', 'v', 'close', 'delay']
    N = ['α', 'Pitch', '上下の速度', '対象物の高さ', '狙い', '最下点の高さ', '直径', '速度', '閉鎖速度', '遅れ']
    y = np.arange(len(n))
    a.barh(y + .2, [100 * a_['with_all_interactions'][k] for k in n], height=.36, color='#b7d3f6', label='ほかの変数との組合せも含む'), a.barh(y - .2, [100 * a_['alone'][k] for k in n], height=.36, color=BLUE, label='単独')
    a.set(yticks=y, yticklabels=N, xlabel='成功率のばらつきに占める割合 [%]', title='どの変数が効くか'), a.invert_yaxis(), a.legend(loc='lower right'), a.grid(axis='y', visible=False)
    fig.tight_layout()
    save(fig, 'f07_model', dict(calibration={k: z[k]['said_and_found'] for k in ('near_the_border', 'even_over_all_ranges')}, importance={k: a_[k] for k in ('alone', 'with_all_interactions')}))


def f08_grasp():
    """行動の4個の数が把持の姿勢を決める。"""
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.2), gridspec_kw=dict(width_ratios=(1, 1.05)))
    g = M['knots']['notes']
    a = ax[0]
    o, e = S['obj'][:2] * 1000, np.array([np.cos(g['head']), np.sin(g['head'])])
    l = np.array([-e[1], e[0]])
    thing(a, dict(obj=o, d=S['d'] * 1000))
    q = 1000 * np.array(g['place_g'])
    gripper(a, (*q, g['yaw_g']), scale=1000, alpha=.55)
    a.plot(*(np.array([o - 90 * e, o + 90 * e])).T, color=MUTED, lw=.8, ls=':'), a.plot(*(np.array([q - 90 * e, q + 70 * e])).T, color=BLUE, lw=1.3)
    a.plot(*(np.array([o, o + 1000 * g['across'] * l])).T, color=GREEN, lw=2.2, zorder=9), a.plot(*q, 'o', color=INK, ms=4, zorder=10)
    a.annotate(f"横の狙い {1000 * g['across']:.1f} mm\n= 42 sin 36.2° {1000 * g['correction']:+.1f}", o + 500 * g['across'] * l, xytext=(38, 34), textcoords='offset points', fontsize=7.5, arrowprops=dict(arrowstyle='-', lw=.6), zorder=11)
    a.annotate('TCP の通り道', q + 62 * e, xytext=(-10, 12), textcoords='offset points', fontsize=7.5), a.annotate('対象物の中心を通る線', o + 60 * e, xytext=(-75, -26), textcoords='offset points', fontsize=7.5, arrowprops=dict(arrowstyle='-', lw=.5))
    a.set(aspect='equal', xlim=(150, 390), ylim=(660, 880), xlabel='x [mm]', ylabel='y [mm]', title='1936番の把持点')
    a = ax[1]
    for x, al in enumerate((0, 15, 30, 45, 50)):
        r, c = np.radians(al), np.array([x * 190., 0])
        sd = 42 * np.sin(r)
        e = np.array([0, 1.])
        gripper(a, (c[0] - sd, 0, np.pi / 2 - r), scale=1000, lw=.6)
        a.add_patch(Circle(c, 20, fc=OBJ, ec=INK, lw=.6, zorder=6, alpha=.9))
        a.plot([c[0] - sd] * 2, [-95, 75], color=BLUE, lw=1), a.plot([c[0]] * 2, [-60, 60], color=MUTED, lw=.7, ls=':')
        a.text(c[0] - 10, 88, f'α = {al}°\n{sd:.1f} mm', ha='center', fontsize=7.5)
    a.set(aspect='equal', xlim=(-110, 860), ylim=(-170, 190)), a.text(375, 210, 'α ごとの狙い（進行方向は上、TCP は青い線の上）', ha='center', fontsize=8)
    a.axis('off')
    fig.tight_layout()
    save(fig, 'f08_grasp', dict(aims_mm={a_: 42 * np.sin(np.radians(a_)) for a_ in (0, 15, 30, 45, 50)}))


def f08_heights():
    import torch
    from ee_field_rl import trajectory as T, config as F
    import train5 as T5
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.5))
    s0 = T5.ready({k: torch.as_tensor(np.array(v), dtype=torch.float32)[None] for k, v in S.items()})
    th = torch.linspace(0, 30, 61, device='cuda:0') * GM.D
    form = F.FREE | dict(LEAVE='single')
    D = {}
    for a, h in zip(ax, (.06, .10)):
        s = s0 | dict(h=torch.full((61,), h, device='cuda:0'), top=s0['top'].expand(61))
        lo, hi = (1000 * x.cpu().numpy() for x in T.heights(s, th, form))
        b = lo - 3
        t = (th / GM.D).cpu().numpy()
        a.fill_between(t, lo, hi, color='#b7d3f6', label='方策が選べる範囲'), a.plot(t, b, color=INK2, lw=1, ls='--', label='グリッパの最下点が天板に触れる高さ'), a.axhline(1000 * h, color=OBJ, lw=1.2, label='対象物の上端')
        a.plot(t, 1000 * h - 12 + 12.4 * np.sin(np.radians(t)), color=RED, lw=1, ls=':', label='IR が上端の12 mm下を通る高さ')
        a.set(xlabel='Pitch [度]', ylabel='TCP の高さ（天板から）[mm]', title=f'対象物の高さ {1000 * h:.0f} mm', ylim=(0, 110))
        D[f'h{h}'] = dict(pitch=t, lo=lo, hi=hi)
    fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=7.2)
    fig.tight_layout(rect=(0, .14, 1, 1))
    save(fig, 'f08_heights', D)


def f08_vias():
    """同じ開始条件から、経由点 0・1・2 個を方策に選ばせた代表の軌道（最も確からしい値）。"""
    import torch
    from ee_field_rl import estimate as ES, trajectory as T
    import train5 as T5
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.2))
    out = {}
    s = T5.ready({k: torch.as_tensor(np.array(v), dtype=torch.float32)[None] for k, v in S.items()})
    for a, name, ti in zip(ax, ('n3_V8_u0', 'n3_V8_u25'), ('学習前の重み（u0）', '学習後の重み（u25）')):
        actor, form = ES.load(name=name)
        board(a, S), thing(a, S, r=.04), exit_(a, S, text=None)
        with torch.no_grad():
            d = actor.dist(T.observe(s))
            for k in range(3):
                x = d['mean'][:, k, 0]
                P = T.plans(s, torch.tensor([k], device='cuda:0'), x, form)
                R = P['R'][0][0, :int(P['ticks'][0])].cpu().numpy()
                y = GM.to_plan(x[0].double().cpu().numpy())
                q = GM.plan(S, k, x[0].double().cpu().numpy(), lambda p: float(s['low'](torch.tensor([p], device='cuda:0', dtype=torch.float32))[0]))
                a.plot(R[:, 0], R[:, 1], color=COL[k], label=f'{k}個  P={float(d["kind"][0, k].exp()):.3f}  {P["ticks"][0] * .01:.1f} s' + ('' if bool(P['fine'][0]) else '（制限外）'), zorder=4)
                for j in range(1, k + 1):
                    a.plot(*q['curve'].P[j + (0 if q['g'] == k + 1 else 1), :2], 's', color=COL[k], ms=5, mec='w', zorder=6)
                out[f'{name}_{k}'] = dict(way=R[::4, :2].round(3), vias=q['curve'].P[1:-2, :2], probability=float(d['kind'][0, k].exp()), seconds=float(P['ticks'][0]) * .01, fine=bool(P['fine'][0]))
        a.plot(*S['p0'][:2], 'o', color=INK, ms=5, zorder=7)
        same(a), a.set_title(ti), a.legend(loc='upper center', bbox_to_anchor=(.5, -.2), ncol=1, title='経由点の数・選ぶ確率・時間', title_fontsize=7.5)
    fig.tight_layout()
    save(fig, 'f08_vias', out)


def f08_curved():
    """経由点なしでも曲がる：把持の進行方向だけを変えた1本の5次曲線。"""
    fig, ax = plt.subplots(figsize=(4.9, 3.0))
    P0, V0 = np.array([-3., 0, .2, 0, 0]), np.array([.6, 0, 0, 0, 0])
    L = GM.limits(2.)
    for h, c in ((-90, GREEN), (-45, BLUE), (0, MUTED), (45, BLUE), (90, GREEN)):
        u = GM.unit(np.radians(h))
        P1, V1 = np.array([0, 0, .05, 0, 0]), np.array([*(1.1 * u), 0, 0, 0])
        m, n = GM.build(np.stack((P0, P1)), np.stack((V0, V1)), np.zeros(5), L, [1.1])
        q = m.sample(np.linspace(0, m.t[-1], 200))[0]
        ax.plot(q[:, 0], q[:, 1], color=c)
        vec(ax, (0, 0), .45 * u, c, f'{h}°', off=(3, 2), size=7.5)
    ax.plot(-3, 0, 'o', color=INK, ms=5), vec(ax, (-3, 0), (.5, 0), INK, '初速度', off=(-10, 6), size=7.5)
    same(ax), ax.set_title('把持の瞬間の進行方向だけを変えた5本（ほかは同じ）')
    save(fig, 'f08_curved')


def f09_hand():
    """第9章の手計算の例：1次元、0→1 m、2 s。"""
    fig, ax = plt.subplots(1, 4, figsize=(6.9, 1.95))
    t = np.linspace(0, 2, 200)
    for v1, c, n in ((0., BLUE, '終わりの速度 0'), (1., ORANGE, '終わりの速度 1 m/s')):
        z = np.zeros(5)
        e = np.eye(5)[0]
        d = GM.poly(GM.quintic(z, z, z, e, v1 * e, z, 2.), t)
        for a, x, y in zip(ax, d, ('位置 [m]', '速度 [m/s]', '加速度 [m/s²]', 'ジャーク [m/s³]')):
            a.plot(t, x[:, 0], color=c, label=n), a.set(xlabel='時刻 [s]', title=y)
    fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=2)
    fig.tight_layout(rect=(0, .1, 1, 1))
    save(fig, 'f09_hand')


def f09_continuity():
    """C0〜C3：同じ節点を、つなぎ目の条件だけ変えて結ぶ。"""
    P = np.zeros((3, 5))
    P[:, 0] = (0, 1, 1.4)
    fig, ax = plt.subplots(4, 4, figsize=(6.9, 4.6), sharex=True)
    T, z = np.array([1., 1.]), np.zeros(5)
    V, A = np.zeros((3, 5)), np.zeros((3, 5))
    t = np.linspace(0, 2, 401)
    V[1, 0] = .7
    lin_ = (np.interp(t, [0, 1, 2], P[:, 0]), np.where(t < 1, 1, .4), 0 * t, 0 * t)
    cub = []
    for k in range(2):                                                      # 3次：速度だけ一致
        d, a, b = P[k + 1, 0] - P[k, 0], V[k, 0], V[k + 1, 0]
        cub.append([P[k, 0], a, 3 * d - 2 * a - b, a + b - 2 * d])
    cu = [np.where(t < 1, *(f(c, t - k) for k, c in enumerate(cub))) for f in (lambda c, u: c[0] + c[1] * u + c[2] * u ** 2 + c[3] * u ** 3, lambda c, u: c[1] + 2 * c[2] * u + 3 * c[3] * u ** 2, lambda c, u: 2 * c[2] + 6 * c[3] * u, lambda c, u: 6 * c[3] + 0 * u)]
    L = GM.limits(9.)
    c2 = [x[:, 0] for x in GM.Curve(P, V, A, T, L).sample(t)]
    c3 = [x[:, 0] for x in GM.Curve(P, V, GM.inner_accelerations(P, V, z, z, T), T, L).sample(t)]
    for j, (d, n) in enumerate(((lin_, 'C0：位置だけ\n（折れ線）'), (cu, 'C1：速度まで\n（3次）'), (c2, 'C2：加速度まで\n（5次、節点の加速度0）'), (c3, 'C3：ジャークまで\n（5次、加速度を解く）'))):
        for i, (x, y) in enumerate(zip(d, ('位置', '速度', '加速度', 'ジャーク'))):
            x = np.array(x, float)
            x[200] = np.nan
            ax[i, j].plot(t, x, color=COL[0] if j != 2 else ORANGE, lw=1.3), ax[i, j].axvline(1, color=MUTED, lw=.7, ls=':')
            if j == 0:
                ax[i, j].set_ylabel(y)
        ax[0, j].set_title(n, fontsize=8), ax[3, j].set_xlabel('時刻 [s]')
    for i in range(4):
        lo, hi = min(a.get_ylim()[0] for a in ax[i]), max(a.get_ylim()[1] for a in ax[i])
        for a in ax[i]:
            a.set_ylim(lo, hi)
    fig.tight_layout()
    save(fig, 'f09_continuity')


def f09_time():
    """1936番：時間の倍率と、限界に対する割合。"""
    k = M['knots']
    fig, ax = plt.subplots(figsize=(4.9, 2.5))
    for n, c, l in (('approach', BLUE, '接近'), ('leaving', ORANGE, '離脱')):
        q = k[n]['pieces'][0]
        ax.plot(GM.FAC, q['shares'], 'o-', color=c, ms=3.5, lw=1.2, label=f"{l}：最初の見積もり T0 = {q['T0']:.2f} s、選ばれた倍率 {q['factor']}")
        ax.plot(q['factor'], q['shares'][list(GM.FAC).index(q['factor'])], 'o', color=c, ms=8, mfc='none')
    ax.axhline(.98, color=INK, lw=1, ls='--'), ax.text(3.2, 1.0, '許す上限 0.98', fontsize=7.5)
    ax.set(xlabel='T0 に掛ける倍率', ylabel='限界に対する最大の割合', xscale='log', xticks=(.5, .7, 1, 1.5, 2, 3, 4, 6), xticklabels=('0.5', '0.7', '1', '1.5', '2', '3', '4', '6'), ylim=(.6, 2.5)), ax.legend()
    ax.minorticks_off()
    save(fig, 'f09_time')


def f09_five():
    """1936番の5成分と限界。"""
    t, D = np.array(H['t']), [np.array(H[k]) for k in 'pvaj']
    L = GM.limits(float(S['v_max']))
    deg = 180 / np.pi
    fig, ax = plt.subplots(4, 4, figsize=(6.9, 6.0), sharex=True)
    for j, (n, u) in enumerate((('水平（x, y）', 'm'), ('高さ z', 'm'), ('Yaw', '度'), ('Pitch', '度'))):
        for i in range(4):
            a = ax[i, j]
            s = deg if j > 1 else 1
            if j == 0:
                a.plot(t, D[i][:, 0], color=BLUE, lw=1.2, label='x'), a.plot(t, D[i][:, 1], color=ORANGE, lw=1.2, label='y')
                if i:
                    a.plot(t, np.hypot(D[i][:, 0], D[i][:, 1]), color=INK, lw=1, label='大きさ')
            else:
                a.plot(t, s * D[i][:, j + 1], color=BLUE, lw=1.3)
            if i:
                b = s * L[i - 1, j]
                a.axhline(b, color=RED, lw=.9, ls='--'), a.axhline(-b, color=RED, lw=.9, ls='--')
            a.axvline(M['tg'], color=MUTED, lw=.8, ls=':')
            a.set_ylabel(('{}', '{}/s', '{}/s²', '{}/s³')[i].format(u), fontsize=7)
        ax[0, j].set_title(n), ax[3, j].set_xlabel('時刻 [s]')
    ax[1, 0].legend(fontsize=6, loc='lower right', ncol=3, columnspacing=.8, handlelength=1)
    for i, n in enumerate(('位置', '速度', '加速度', 'ジャーク')):
        ax[i, 0].annotate(n, (-.62, .5), xycoords='axes fraction', rotation=90, va='center', fontsize=8.5, fontweight='bold')
    fig.tight_layout()
    save(fig, 'f09_five')


def f09_cut():
    """把持点で切る理由：離脱の行動だけを変えたときの接近の変化（1936番、計画だけ）。"""
    k = M['knots']
    P, V, a0 = np.array(k['P']), np.array(k['V']), GM.pad(S['a0'])
    L = GM.limits(float(S['v_max']))
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.6), sharex=True, sharey=True)
    out = {}
    for a, mode in zip(ax, ('one', 'cut')):
        for n, (dx, c) in enumerate(((0, INK), (45, BLUE), (-45, ORANGE), (90, GREEN))):
            Q, W = P.copy(), V.copy()
            r = np.radians(dx)
            R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
            Q[2, :2] = P[1, :2] + R @ (P[2, :2] - P[1, :2])
            W[2, :2] = R @ V[2, :2]
            T = np.array(k['T'])
            A = GM.inner_accelerations(Q, W, a0, 0 * a0, T) if mode == 'one' else np.stack((a0, 0 * a0, 0 * a0))
            m = GM.Curve(Q, W, A, T, L)
            p = m.sample(np.linspace(0, m.t[-1], 400))[0]
            a.plot(p[:, 0], p[:, 1], color=c, lw=1.3, label=f'出口を {dx:+d}° 回す' if dx else '元の出口')
            out[f'{mode}_{dx}'] = p[::4, :2].round(3)
        board(a, S), thing(a, S, r=.04), same(a)
        a.set_title('全体を1本として解く（g1 まで）' if mode == 'one' else '把持点で切る（g2 以降、V8）')
    ax[0].legend(fontsize=6.8, loc='lower left')
    fig.tight_layout()
    b = lambda q: np.array(out[q])
    n = int(100 * k['T'][0] / sum(k['T']))
    out['largest_change_of_the_approach_mm'] = {m: max(1000 * float(np.hypot(*(b(f'{m}_{d}')[:n] - b(f'{m}_0')[:n]).T).max()) for d in (45, -45, 90)) for m in ('one', 'cut')}
    print(out['largest_change_of_the_approach_mm'])
    save(fig, 'f09_cut', out)


def f09_smooth():
    """内側の節点の加速度：0 と、ジャークが連続になる値（経由点2個の例、時間は同じ）。"""
    P, V = np.zeros((4, 5)), np.zeros((4, 5))
    P[:, :2] = [[-2.5, 0], [-1.2, 1.0], [-.2, .9], [.4, 0]]
    V[:, :2] = [[.8, .3], [.9, .25], [.8, -.5], [.3, -1.0]]
    T, z, L = np.array([1.7, 1.2, 1.2]), np.zeros(5), GM.limits(2.)
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.3))
    t = np.linspace(0, T.sum() - 1e-6, 600)
    J = {}
    for n, A, c in (('加速度 0', np.zeros((4, 5)), ORANGE), ('ジャークが連続', GM.inner_accelerations(P, V, z, z, T), BLUE)):
        m = GM.Curve(P, V, A, T, L)
        p, _, a, j = m.sample(t)
        J[n] = m.J
        ax[0].plot(p[:, 0], p[:, 1], color=c, label=n), ax[1].plot(t, a[:, 0], color=c), ax[2].plot(t, j[:, 0], color=c, label=f'∫j²dt = {m.J:.0f}')
    ax[0].plot(P[:, 0], P[:, 1], 's', color=INK, ms=4, zorder=5), same(ax[0]), ax[0].legend(loc='lower center'), ax[0].set_title('経路')
    for a, n in ((ax[1], 'x の加速度 [m/s²]'), (ax[2], 'x のジャーク [m/s³]')):
        a.set(xlabel='時刻 [s]', title=n)
        for x in np.cumsum(T)[:-1]:
            a.axvline(x, color=MUTED, lw=.7, ls=':')
    ax[2].legend()
    fig.tight_layout()
    save(fig, 'f09_smooth', dict(jerk2=J, P=P[:, :2], V=V[:, :2], T=T))


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('f0') and callable(f) and (len(sys.argv) < 2 or sys.argv[1] in n):
            f()

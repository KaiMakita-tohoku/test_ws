"""第4〜6章の図。python figs_b.py [名前の一部]"""
from draw import *                                                           # noqa: F403
import guide_math as GM

M, H = get('trace_main'), get('series_main')
S = {k: np.array(v) if isinstance(v, list) else v for k, v in M['scene'].items()}


def f04_gripper():
    """URDF/メッシュから取り出した代表点と、実装の定数。"""
    d = json.load(open(SRC / 'ee_trajectory_isaac/assets/ee_points.json'))
    from scipy.spatial import ConvexHull
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.9))
    for a, (i, j, yl) in zip(ax, ((0, 1, 'y [mm]（左が正）'), (0, 2, 'z [mm]（上が正）'))):
        for k, c in (('ee_base', '#e3e2dd'), ('finger_1', '#c9c8c1'), ('finger_2', '#c9c8c1')):
            q = np.array(d[k]) * 1000
            q[:, 1] += {'ee_base': 0, 'finger_1': -34.388, 'finger_2': 34.388}[k]
            h = ConvexHull(q[:, [i, j]])
            a.add_patch(Polygon(q[h.vertices][:, [i, j]], closed=True, fc=c, ec=INK2, lw=.8, zorder=3 if k != 'ee_base' else 2, alpha=.95))
        a.plot(0, 0, 'o', color=INK, ms=4, zorder=8)
        a.set(xlabel='x [mm]（指先の向きが正）', ylabel=yl, aspect='equal')
    a = ax[0]
    a.plot([12.4, 12.4], [-35.9, 35.9], color=RED, lw=1.4, ls='--', zorder=7)
    a.add_patch(Circle((20, 0), 20, fc=OBJ, ec=INK, lw=.6, alpha=.55, zorder=4))
    a.annotate('IR の光線\n(TCP の 12.4 mm 前)', (12.4, -20), xytext=(52, -28), fontsize=7.5, arrowprops=dict(arrowstyle='-', lw=.6, color=INK2), zorder=9)
    a.annotate('TCP', (0, 0), xytext=(-19, -14), fontsize=8, zorder=9), a.text(46, 6, '対象物\n（直径 40 mm）', fontsize=7.5, zorder=9)
    a.annotate('', (-22, -35.9), (-22, 35.9), arrowprops=dict(arrowstyle='<->', lw=.9, color=INK)), a.text(-52, 0, '最大開口\n71.8 mm', ha='right', va='center', fontsize=7.5, zorder=9)
    a.set(xlim=(-130, 125), ylim=(-95, 95), title='上から見た図（Pitch 0）')
    a = ax[1]
    a.annotate('TCP', (0, 0), xytext=(4, 30), fontsize=8, zorder=9, arrowprops=dict(arrowstyle='-', lw=.6, color=INK2))
    low = min(np.array(d['ee_base'])[:, 2].min(), np.array(d['finger_1'])[:, 2].min()) * 1000
    a.axhline(low, color=MUTED, lw=.8, ls=':'), a.text(60, low - 11, f'最も低い点 {low:.1f} mm', fontsize=7.5)
    a.set(xlim=(-130, 125), ylim=(-75, 115), title='横から見た図（本体の上はカメラなど）')
    fig.tight_layout()
    save(fig, 'f04_gripper', dict(note='凸包の輪郭。点は assets/ee_points.json（URDFの衝突形状から抽出）', lowest_mm=low, ir_x_mm=12.4, opening_mm=71.8))


def f04_crank():
    import torch
    from ee_grasp_field import crank as C
    f = torch.linspace(0, C.OPEN, 200, dtype=torch.float64)
    q, J = C.travel(f) * 1000, C.slope(f) * 1000
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.1))
    ax[0].plot(np.degrees(f), q, color=BLUE), ax[0].set(xlabel='クランク角 φ [度]', ylabel='指1本の位置 q [mm]', title='角度と指の位置')
    ax[1].plot(q, J, color=BLUE), ax[1].set(xlabel='指の位置 q [mm]', ylabel='J = dq/dφ [mm/rad]', title='てこ比', ylim=(0, 50))
    for t, c, n in ((1.3, BLUE, '定格 1.3 N·m'), (4.1, ORANGE, '最大 4.1 N·m')):
        ax[2].plot(q, (t - C.FRICTION) / (2 * J / 1000), color=c, label=n)
    ax[2].set(xlabel='指の位置 q [mm]', ylabel='指1本の力 [N]', title='静止時の把持力（理論）', ylim=(0, 125)), ax[2].legend()
    fig.tight_layout()
    save(fig, 'f04_crank', dict(phi_rad=f, q_mm=q, J_mm_per_rad=J, source='ee_grasp_field/crank.py の式。メーカー仕様と寸法からの理論値で、実測ではない'))


def f04_closing():
    r, tg = H['real'], M['judged']
    b = tg['beam']
    i = np.arange(b - 8, b + 32)
    t = (i - b) * 10
    q = np.array(r['q'])[i] * 1000
    fig, ax = plt.subplots(3, 1, figsize=(6.5, 4.2), sharex=True, gridspec_kw=dict(height_ratios=(1.5, 1, .9)))
    ax[0].plot(t, 2 * (q.mean(1) + 1.5), color=BLUE, label='開口（2本の指の間）'), ax[0].axhline(S['d'] * 1000, color=OBJ, ls='--', lw=1, label=f'対象物の直径 {S["d"] * 1000:.1f} mm')
    ax[0].set(ylabel='開口 [mm]', ylim=(0, 78)), ax[0].legend(loc='lower left')
    ax[1].plot(t, np.array(r['pressed'])[i], color=ORANGE), ax[1].set(ylabel='両指が押している\n時間の割合')
    ax[2].step(t, np.array(r['state'])[i], where='post', color=INK2), ax[2].set(ylabel='グリッパの状態', yticks=(0, 1, 2), yticklabels=('開', '閉鎖中', '停止'), xlabel='IR が反応した刻みからの時間 [ms]')
    for a in ax:
        for x, n, c in ((0, 'IR 反応', RED), ((tg['both'] - b) * 10, '両指が接触', GREEN), ((tg['hold'] - b) * 10, '保持の確定', VIOLET)):
            a.axvline(x, color=c, lw=1)
            if a is ax[0]:
                a.text(x + 2, 72, n, fontsize=7.5, va='bottom')
    fig.tight_layout()
    save(fig, 'f04_closing', dict(t_ms=t, opening_mm=2 * (q.mean(1) + 1.5), share_of_the_tick_both_fingers_press=np.array(r['pressed'])[i], state=np.array(r['state'])[i], both_ms=(tg['both'] - b) * 10, hold_ms=(tg['hold'] - b) * 10))


def f04_speed():
    """閉鎖速度と通過把持：既存の結果 closing.json"""
    z = json.load(open(SRC / 'ee_grasp_field/results/closing.json'))
    return z


def f05_rays():
    o, b, r = S['obj'][:2], M['observation']['bearing'], np.array(M['observation']['rays'])
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.3), gridspec_kw=dict(width_ratios=(1, 1.15)))
    a = ax[0]
    board(a, S), thing(a, S, r=.022)
    for i in range(16):
        w = b + 2 * np.pi * i / 16
        e = o + r[i] * np.array([np.cos(w), np.sin(w)])
        a.plot(*zip(o, e), color=BLUE, lw=1, zorder=4), a.plot(*e, 'o', color=BLUE, ms=2.5, zorder=5)
        k = max(r[i], .09) + .07
        if i not in (9, 10, 11, 13, 14):
            a.text(o[0] + k * np.cos(w), o[1] + k * np.sin(w), str(i), fontsize=7, ha='center', va='center', zorder=6)
    d = np.array([np.cos(b), np.sin(b)])
    vec(a, o + .36 * d, .28 * d, VIOLET, '開始位置の向き\n（0番の光線）', off=(-30, 6))
    same(a, (-.75, 1.1), (-.65, 1.35)), a.set_title('対象物の中心から机の縁まで、16方向')
    a = ax[1]
    x = np.array(M['observation']['code'])
    a.bar(np.arange(52), x, color=[BLUE if i < 13 else GREEN if i < 16 else VIOLET if i < 20 else MUTED if i < 36 else ORANGE for i in range(52)], width=.75)
    a.axhline(0, color=INK2, lw=.6)
    for p, n in ((6, 'EEの状態\n0〜12'), (15, '出口\n13〜15'), (20.5, '制限・寸法\n16〜19'), (28.5, '距離の対数\n20〜35'), (44, '距離 [m]\n36〜51')):
        a.text(p, 2.05 if p not in (15, 20.5) else 1.25 if p == 15 else 1.75, n, ha='center', fontsize=6.8)
    a.set(xlabel='観測の番号', ylabel='値（ネットワークに入る値）', ylim=(-3, 2.7), title='1936番の観測 52 個')
    fig.tight_layout()
    save(fig, 'f05_rays', dict(rays_m=r, observation=x))


def f06_network():
    fig, ax = canvas(6.9, 2.9, 100, 42)
    a = box(ax, 0, 16, 10, 14, '観測 o\n52', 'data')
    b = box(ax, 15, 16, 15, 14, '全結合 256\nLayerNorm\nSiLU', 'learned')
    c = box(ax, 35, 16, 15, 14, '全結合 256\nLayerNorm\nSiLU', 'learned')
    d = box(ax, 58, 31, 19, 8, 'kind：3個 → softmax', 'learned', size=7.5)
    e = box(ax, 58, 19, 19, 8, 'mean：37個（共通）', 'learned', size=7.5)
    f = box(ax, 58, 8, 19, 8, 'shift：3 × 37個', 'learned', size=7.5)
    g = box(ax, 84, 31, 16, 8, '経由点数の確率\nP(k | o)', 'data', size=7.5)
    h = box(ax, 84, 13, 16, 11, '平均 μ(o, k)\n= mean + shift[k]', 'data', size=7.5)
    i = box(ax, 35, 1.5, 15, 8, 'log σ：37個\n（o に依存しない）', 'learned', size=7)
    for p, q in ((a, b), (b, c)):
        arrow(ax, p['r'], q['l'])
    for q in (d, e, f):
        arrow(ax, c['r'], q['l'])
    arrow(ax, d['r'], g['l']), arrow(ax, e['r'], h['l']), arrow(ax, f['r'], h['l'])
    ax.text(50, -2, 'V8 では混合の成分は1つなので、図にない出力 part（3個）は常に確率1になり、働かない', ha='center', fontsize=7.2, color=INK2)
    save(fig, 'f06_network')


def f06_mask():
    u = np.zeros((3, 37))
    u[:, 24:36] = 1
    u[1:, :8] = 1
    u[2, 8:16] = 1
    u[:, [6, 14]] = 0
    import torch
    z = torch.load(CACHE / 'n3_V8_u25.pt', map_location='cpu', weights_only=False)['net']['head.use'].int().numpy()
    assert (z == u).all(), '図の表と保存済みモデルのマスクが違う'
    fig, ax = plt.subplots(figsize=(6.9, 1.9))
    from matplotlib.colors import ListedColormap
    ax.imshow(u, aspect='auto', cmap=ListedColormap(['#efeeea', '#8ab4ee']), extent=(-.5, 36.5, 2.5, -.5))
    for x in np.arange(-.5, 37, 1):
        ax.axvline(x, color='w', lw=1)
    for x in (7.5, 15.5, 23.5, 30.5):
        ax.axvline(x, color=INK, lw=1)
    for y in (.5, 1.5):
        ax.axhline(y, color='w', lw=2)
    ax.set(yticks=(0, 1, 2), yticklabels=('k = 0（12個）', 'k = 1（19個）', 'k = 2（26個）'), xticks=range(0, 37, 2), xlabel='行動の番号')
    ax.grid(False)
    for x, n in ((3.5, '経由点1'), (11.5, '経由点2'), (19.5, '離脱の経由点（V8では不使用）'), (27, '把持'), (33.5, '出口')):
        ax.text(x, -.62, n, ha='center', fontsize=7.5)
    save(fig, 'f06_mask', dict(use=u.astype(int), count=u.sum(1).astype(int)))


def f06_gauss():
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.2))
    m, s = M['actor']['mean'][34], M['actor']['std'][34]
    x = np.linspace(-1.2, 2.4, 500)
    p = np.exp(-.5 * ((x - m) / s) ** 2) / s / np.sqrt(2 * np.pi)
    a = ax[0]
    a.plot(x, p, color=BLUE), a.fill_between(x, p, where=x > 1, color='#dbe8fa'), a.axvline(m, color=INK, lw=1, ls='--'), a.axvline(1, color=MUTED, lw=1)
    a.text(-1.15, .85, f'平均 μ={m:.3f}\n（推論で使う値）', fontsize=7), a.text(1.05, .8, '範囲の外\n→ 1 に切る', fontsize=7)
    a.set(title='引く数 $x_{34}$（αを決める）の確率密度', xlabel='$x_{34}$', ylim=(0, 1.25))
    a = ax[1]
    y = np.linspace(-1, 1, 100)
    a.plot(y, 50 * y, color=BLUE), a.plot(m, 50 * m, 'o', color=INK, ms=5), a.annotate(f'α = 50° × {m:.3f}\n= {50 * m:.1f}°', (m, 50 * m), xytext=(-.9, 30), fontsize=7.5, arrowprops=dict(arrowstyle='-', lw=.6))
    a.set(title='範囲への変換', xlabel='$y_{34}$', ylabel='α [度]')
    a = ax[2]
    from scipy.stats import norm
    e = np.linspace(-50, 50, 41)
    c = (e[1:] + e[:-1]) / 2
    w = norm.cdf(e[1:] / 50, m, s) - norm.cdf(e[:-1] / 50, m, s)
    a.bar(c, w * 100, width=2.2, color=BLUE)
    a.bar(50, 100 * (1 - norm.cdf(1, m, s)), width=2.2, color=ORANGE), a.text(46, 100 * (1 - norm.cdf(1, m, s)) - 1, '上限に\n集まる分', fontsize=7, ha='right', va='top')
    a.set(title='実際に実行される α の確率', xlabel='α [度]', ylabel='確率 [%]')
    fig.tight_layout()
    save(fig, 'f06_gaussian', dict(mean=m, std=s, share_at_the_limit=1 - norm.cdf(1, m, s)))


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('f0') and n != 'f04_speed' and callable(f) and (len(sys.argv) < 2 or sys.argv[1] in n):
            f()

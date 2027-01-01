"""第15〜17章の図。python figs_e.py [名前の一部]"""
from draw import *                                                           # noqa: F403
import guide_math as GM

J = lambda f: json.load(open(RESULTS / f))
V = {'V4': MUTED, 'V7': YELLOW, 'V8': BLUE}


def f15_timeline():
    fig, ax = canvas(6.9, 7.4, 100, 118)
    R = [('逐次的な方策（〜第19段階）', 'EE単体を刻みごとに制御。物理・判定・報酬の基礎を作る', '離脱の先読みと学習信号が弱く、一体の軌道へ移る', 'past'),
         ('一体の軌道＋混合ガウス', '1回の出力で接近・把持・離脱。全身の予測器を報酬に使用', '把持 97.7 %、全身 60.9 %。目標に届かず', 'past'),
         ('種類別の分布・条件付き Flow', '分布の表現力を上げれば良くなるか', '混合ガウスとの差 0.0±9.5 点 → 不採用', 'past'),
         ('報酬 RB・RW（全身の比重）', '全身の予測を強く報酬に入れれば良くなるか', '予測は上がるが全身の成立は改善せず → 評価器を外す', 'past'),
         ('g1 → g2（幾何条件だけの報酬）', '曲線を把持点で切る', '全身 35.9 → 43.8 %。停止基準 45 % に届かず。切る方式は継続', 'past'),
         ('g3（Pitch を追加）', '経由点・出口の Pitch も学習', '主評価 7.0 % と悪化。出口の Pitch が学習されず', 'past'),
         ('把持可能領域の探索（213万試行）', '新しいグリッパで、どの通り方なら取れるかを先に測る', 'α・Pitch・速度・高さ・狙いの範囲と 42 mm sin α', 'keep'),
         ('V0・V1（f1）', '進行方向と Yaw を分ける（α）、把持速度 1.5 m/s まで', '把持 95.3 %、保持の瞬間は速いが、把持後に急減速', 'keep'),
         ('V3・V4（n1）', '縁に近い配置、0.5 m/s の最低速度を出口まで', '出口まで 0.5 m/s 以上 19.1 → 55.1 %。遠回り 3.2 m が残る', 'keep'),
         ('V6・V7（n2）', '離脱の経由点をなくし1本の曲線へ（V7）', '主評価 2.1 → 43.6 %。近道が +7.2 点 → 保留', 'keep'),
         ('V8（n3）', '近道・過剰進入の費用（重み 0.2）', '近道が減り、主評価を維持 → 採用', 'keep'),
         ('最終評価（未使用 2,048条件）', 'V4・V7・V8 を一度だけ比較', '主評価 A 44.6 %、B 47.2 %。合格条件をすべて満たす', 'keep')]
    y = 109
    for i, (n, w, r, k) in enumerate(R):
        box(ax, 0, y, 28, 7.2, n, 'learned' if k == 'keep' else 'geom', size=7.5, bold=True)
        ax.text(30, y + 5.1, w, fontsize=7.6, va='center'), ax.text(30, y + 1.9, '→ ' + r, fontsize=7.6, va='center', color=INK2)
        if i < len(R) - 1:
            arrow(ax, (14, y), (14, y - 2.3))
        y -= 9.5
    ax.text(0, 1, '青：V8 に残ったもの　　灰：採用しなかった方式、または土台として置き換えたもの', fontsize=7.5, color=INK2)
    save(fig, 'f15_timeline')


def f16_main():
    z = J('final_result.json')['shares']
    K = (('grasp', '厳密な把持'), ('held_to_the_exit', '出口まで保持'), ('to_the_exit_0.5', '出口まで0.5 m/s以上'), ('held_and_detour_up_to_1', '保持し、遠回り1 m以下'), ('short_cut', '近道（少ない方がよい）'), ('main', '主評価'))
    fig, ax = plt.subplots(figsize=(6.9, 3.5))
    for i, (k, n) in enumerate(K):
        for j, v in enumerate(V):
            m, h = z[k][v]['A'][:2]
            ax.barh(i + .27 * (j - 1), m, height=.24, color=V[v], label=v if i == 0 else None, xerr=h, error_kw=dict(lw=.9, ecolor=INK))
            ax.text(m + h + 1, i + .27 * (j - 1), f'{m:.1f}', va='center', fontsize=7)
    ax.set(yticks=range(len(K)), yticklabels=[n for _, n in K], xlim=(0, 108), xlabel='2,048条件に対する割合 [%]（A の平均、線は95%区間）'), ax.invert_yaxis(), ax.legend(loc='lower right'), ax.grid(axis='y', visible=False)
    save(fig, 'f16_main', {n: {v: z[k][v] for v in V} for k, n in K})


def _rows(e='E1'):
    import torch
    z = torch.load(CACHE / 'final_rows.pt', map_location='cpu', weights_only=False)
    a, b = ({k: np.asarray(v) for k, v in z[x]['V8', e].items()} for x in 'XY')
    return a | {k: v for k, v in b.items() if k not in a}, {**{'X_' + k: v for k, v in a.items()}, **{'Y_' + k: v for k, v in b.items()}}


def f16_overlap():
    """主評価を満たさない理由の重なり（V8、E1）。"""
    _, r = _rows()
    g = lambda k: r['X_' + k] if 'X_' + k in r else r['Y_' + k]
    b = lambda k: np.asarray(g(k)).astype(float) > .5
    held, main = b('held_to_the_exit'), b('main')
    bad = {'保持できない': ~held, '0.5 m/s未満': held & ~b('to_the_exit_0.5'), '遠回り1 m超': held & (np.asarray(g('detour_whole_m'), float) > 1), '近道': held & b('short_cut')}
    miss = ~main
    assert (miss == np.any(list(bad.values()), 0)).all(), (miss.sum(), np.any(list(bad.values()), 0).sum())
    N = len(main)
    from itertools import product
    C = {}
    for q in product((0, 1), repeat=4):
        m = np.all([v == bool(x) for v, x in zip(bad.values(), q)], 0).sum()
        if m and any(q):
            C[q] = int(m)
    C = dict(sorted(C.items(), key=lambda x: -x[1]))
    fig, ax = plt.subplots(2, 2, figsize=(6.9, 3.5), gridspec_kw=dict(height_ratios=(1.5, 1), width_ratios=(3, 1), hspace=.08, wspace=.05))
    a = ax[0, 0]
    x = np.arange(len(C))
    a.bar(x, list(C.values()), color=BLUE, width=.6)
    for i, v in enumerate(C.values()):
        a.text(i, v + 6, v, ha='center', fontsize=7.5)
    a.set(ylabel='動作の数', xticks=[], ylim=(0, max(C.values()) * 1.18), title=f'主評価を満たさない {miss.sum():,} 本の理由の組（全 {N:,} 本中）'), ax[0, 1].axis('off')
    a = ax[1, 0]
    for i, q in enumerate(C):
        on = [j for j, v in enumerate(q) if v]
        a.scatter([i] * 4, range(4), color='#dddcd6', s=26), a.scatter([i] * len(on), on, color=BLUE, s=34), a.plot([i, i], [min(on), max(on)], color=BLUE, lw=1.4)
    a.set(yticks=range(4), yticklabels=list(bad), xticks=[], xlim=ax[0, 0].get_xlim(), ylim=(3.6, -.6)), a.grid(False)
    t = [int(v.sum()) for v in bad.values()]
    ax[1, 1].barh(range(4), t, color=MUTED, height=.5), ax[1, 1].set(yticks=[], ylim=(3.6, -.6), xlim=(0, max(t) * 1.35), xlabel='合計（重複あり）')
    for i, v in enumerate(t):
        ax[1, 1].text(v + 12, i, f'{v}', va='center', fontsize=7.5)
    save(fig, 'f16_overlap', dict(total=N, main=int(main.sum()), missed=int(miss.sum()), each=dict(zip(bad, t)), sets={'+'.join(n for n, x in zip(bad, q) if x): v for q, v in C.items()}))
    print('missed', miss.sum(), dict(zip(bad, t)), {'+'.join(n for n, x in zip(bad, q) if x): v for q, v in C.items()})


def f16_groups():
    z = J('final_result.json')['groups']
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.5), sharey=True)
    T = (('start', '開始の位置', dict(front='正面', side='側方', behind='裏側')), ('exit_against_the_line_from_the_start_deg', '曲がる角度（出口の向き）[度]', {}), ('diameter_mm', '対象物の直径 [mm]', {}))
    for a, (k, n, names) in zip(ax, T):
        for i, (g, q) in enumerate(z[k].items()):
            for j, (m, c) in enumerate((('grasp', GREEN), ('main', BLUE))):
                v = q['E1']['V8'][m]
                a.errorbar(i + .12 * (2 * j - 1), v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt='o', color=c, ms=5, lw=1.1, label=('把持', '主評価')[j] if i == 0 else None)
        a.set(xticks=range(len(z[k])), xticklabels=[names.get(g, g.replace(' .. ', '〜').replace('181', '180').replace('51', '50')) for g in z[k]], xlabel=n, ylim=(0, 102))
    ax[0].set_ylabel('割合 [%]（V8、E1）'), ax[0].legend(loc='lower left')
    fig.tight_layout()
    save(fig, 'f16_groups', {k: {g: {m: q['E1']['V8'][m] for m in ('grasp', 'main')} | dict(starts=q['starts']) for g, q in z[k].items()} for k, _, _ in T})


def f17_directions():
    z = J('need_split.json')['frames']
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.7), gridspec_kw=dict(width_ratios=(1, 1.5)))
    a = ax[0]
    al = np.radians(30)
    gripper(a, (0, 0, np.pi / 2 - al), scale=1000, lw=.7)
    a.add_patch(Circle((21, 30), 20, fc=OBJ, ec=INK, lw=.6, zorder=6)), a.add_patch(Circle((21 + 15, 30), 20, fc='none', ec=RED, lw=1.1, ls='--', zorder=7)), a.add_patch(Circle((21, 30 + 40), 20, fc='none', ec=BLUE, lw=1.1, ls='--', zorder=7))
    a.annotate('', (0, 105), (0, -60), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.1)), a.text(-4, 100, '進行方向', fontsize=7.5, ha='right')
    a.text(62, 34, '横のずれ\n→ 指に当たる', fontsize=7.5, color=INK), a.text(46, 78, '進行方向のずれ\n→ IR の時刻が\n  変わるだけ', fontsize=7.5, color=INK)
    a.set(xlim=(-90, 150), ylim=(-95, 115), aspect='equal'), a.axis('off')
    a = ax[1]
    D = {}
    for k, c, n in (('travel: left', RED, '横（進行方向の左右）'), ('travel: travel', BLUE, '進行方向')):
        e = sorted(z[k], key=float)
        x = np.array([float(q) for q in e])
        for m, ls, l in (('said', '-', '把持率の期待値'), ('touched', '--', 'IR前の接触')):
            y = [z[k][q][m][0] if isinstance(z[k][q][m], list) else z[k][q][m] for q in e]
            a.plot(x, y, color=c, ls=ls, lw=1.4, label=f'{n}：{l}')
            D[f'{k} {m}'] = y
        D['error_mm'] = x
    a.axhline(0, color=INK2, lw=.7), a.set(xlabel='対象物の位置の誤差 [mm]', ylabel='誤差なしとの差 [点]', title='誤差の方向で影響が違う（幾何と関数の予測、2,048条件）', ylim=(-45, 105)), a.legend(fontsize=6.4, loc='upper center')
    fig.tight_layout()
    save(fig, 'f17_directions', D)


def f17_blend():
    """補正の曲線 s(u) と、1936番の軌道への重ね合わせ。"""
    u = np.linspace(0, 1, 200)
    fig, ax = plt.subplots(1, 4, figsize=(6.9, 2.0))
    f = (u ** 3 * (10 - 15 * u + 6 * u * u), 30 * u ** 2 * (1 - u) ** 2, 60 * u * (1 - u) * (1 - 2 * u), 60 * (1 - 6 * u + 6 * u * u))
    for a, y, n in zip(ax, f, ('s(u)', "s'(u)　最大 1.875", "s''(u)　最大 5.77", "s'''(u)　最大 60")):
        a.plot(u, y, color=BLUE), a.set(title=n, xlabel='u')
    fig.tight_layout()
    save(fig, 'f17_blend')


def f17_timing():
    M = get('trace_main')
    tg, end = M['tg'], M['seconds']
    b = lambda t, a, c: np.array(GM.blend(t, a, c)) if hasattr(GM, 'blend') else None
    s = lambda t, a, c: (lambda u: u ** 3 * (10 - 15 * u + 6 * u * u))(np.clip((t - a) / (c - a), 0, 1))
    t = np.linspace(tg - 1.2, end, 600)
    fig, ax = plt.subplots(2, 1, figsize=(6.7, 3.4), sharex=True)
    d1, d2, z1, z2 = 18., 6., 8., -3.
    back = s(t, tg + .25, min(tg + 1.25, max(end - .02, tg + .45)))
    one, two = d1 * (s(t, tg - 1, tg - .5) - back), d2 * (s(t, tg - .5, tg - .05) - back)
    a = ax[0]
    a.plot(t - tg, one, color='#8fd6b8', label='1回目（1.0→0.5秒前、上限40 mm）'), a.plot(t - tg, two, color=YELLOW, label='2回目（0.5→0.05秒前、上限20 mm）'), a.plot(t - tg, one + two, color=GREEN, lw=2, label='合計')
    a.set(ylabel='横のずらし [mm]'), a.legend(fontsize=6.8, loc='upper right')
    a = ax[1]
    o, w = z1 * s(t, tg - 1, tg - .5), z2 * s(t, tg - .5, tg - .05)
    a.plot(t - tg, o, color='#8fd6b8'), a.plot(t - tg, w, color=YELLOW), a.plot(t - tg, o + w, color=GREEN, lw=2), a.set(ylabel='高さのずらし [mm]', xlabel='把持の予定時刻からの時間 [s]')
    for a in ax:
        a.axvline(0, color=RED, lw=1)
        for x in (-1, -.5, -.05, .25):
            a.axvline(x, color=MUTED, lw=.7, ls=':')
    ax[1].text(.5, 2.2, '高さは出口まで戻さない', fontsize=7.5)
    fig.tight_layout()
    save(fig, 'f17_timing', dict(note='補正量 18・6・8・−3 mm は説明用の仮の値。曲線の形と時刻は実装と同じ', example=True))


def f17_camera():
    """手首カメラの投影：1936番の計画の1秒前から。"""
    M, H = get('trace_main'), get('series_main')
    s, P = M['scene'], np.array(H['p'])
    F, mx, mz = 1410.6, -.0836, .07
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.7), gridspec_kw=dict(width_ratios=(1.35, 1)))
    a = ax[0]
    a.add_patch(plt.Rectangle((-640, -360), 1280, 720, fc='#fafaf7', ec=INK2, lw=1))
    al = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    D = {}
    for dt, c in ((1., '#b7d3f6'), (.75, '#8ab4ee'), (.5, '#5f9ae8'), (.25, BLUE), (.1, '#184f95')):
        p = P[int(round((M['tg'] - dt) / .01)) - 1]
        q = np.concatenate([np.stack((s['obj'][0] + s['d'] / 2 * np.cos(al), s['obj'][1] + s['d'] / 2 * np.sin(al), 0 * al + z), 1) for z in (s['top'], s['top'] + s['h'])]) - p[:3]
        cy, sy, cp, sp = np.cos(p[3]), np.sin(p[3]), np.cos(p[4]), np.sin(p[4])
        x, l = cy * q[:, 0] + sy * q[:, 1], -sy * q[:, 0] + cy * q[:, 1]
        g = np.stack((cp * x - sp * q[:, 2] - mx, l, sp * x + cp * q[:, 2] - mz), 1)
        if (g[:, 0] < .03).any():
            continue
        u, v = -F * g[:, 1] / g[:, 0], -F * g[:, 2] / g[:, 0]
        D[f'{dt}'] = [u.min(), u.max(), v.min(), v.max()]
        a.add_patch(plt.Rectangle((u.min(), v.min()), np.ptp(u), np.ptp(v), fc='none', ec=c, lw=1.6, clip_on=True)), a.text(u.mean(), (v.max() + 10 if len(D) % 2 == 0 else v.min() - 12), f'{dt} 秒前', fontsize=6.5, ha='center', va='top' if len(D) % 2 == 0 else 'bottom', clip_on=True)
    lo = min([-640] + [v[0] for v in D.values()]) - 60
    hi = max([640] + [v[1] for v in D.values()]) + 60
    a.set(xlim=(max(lo, -2200), min(hi, 2200)), ylim=(900, -500), aspect='equal', xlabel='u [画素]（右が正）', ylabel='v [画素]（下が正）', title='1936番：対象物の枠（1280×720）'), a.grid(False)
    a = ax[1]
    a.plot(0, 0, 's', color=GREEN, ms=8), a.text(.0, -.04, 'カメラ', fontsize=7.5, ha='center')
    for v in (-24.4, 24.4):
        a.plot([0, .42], [0, .42 * np.tan(np.radians(v))], color=MUTED, lw=.9, ls='--')
    a.plot([0, .36], [0, .08], color=BLUE, lw=1.3), a.add_patch(Circle((.36, .08), .02, fc=OBJ, ec=INK, lw=.6)), a.plot([0, .36], [0, 0], color=INK2, lw=.8), a.plot([.36, .36], [0, .08], color=RED, lw=1.2)
    a.text(.2, -.03, '奥行き X', fontsize=7.5, ha='center'), a.text(.37, .03, '横 Y', fontsize=7.5), a.plot([.12, .12], [0, .0267], color=VIOLET, lw=1.8), a.text(.06, .075, 'u = −f Y / X', fontsize=7.5, ha='center')
    a.set(aspect='equal', xlim=(-.05, .46), ylim=(-.21, .21), title='ピンホールモデル（上から）'), a.axis('off')
    fig.tight_layout()
    save(fig, 'f17_camera', dict(box_px=D, focal=F, mount=(mx, mz)))
    print(D)


def f17_results():
    """左：旧モデルの物理1,024本。右：新しい高さモデルの幾何の見込み。比べてはいけない2つを、別の軸に分けて示す。"""
    a_, b_ = J('loop_physics.json'), J('height_single.json')['rows']
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.7))
    a = ax[0]
    N = ('A no correction', 'B LiDAR', 'C picture or LiDAR', 'D no error')
    for i, n in enumerate(N):
        for j, (k, c) in enumerate((('grasp', BLUE), ('contact_before', ORANGE))):
            v = a_['rows'][n]['shares'][k]
            a.bar(i + .2 * (2 * j - 1), v[0], width=.36, color=c, yerr=[[v[0] - v[1]], [v[2] - v[0]]], error_kw=dict(lw=.9), label=('把持', 'IR前の接触')[j] if i == 0 else None), a.text(i + .2 * (2 * j - 1), v[2] + 1.5, f'{v[0]:.1f}', ha='center', fontsize=6.8)
    a.set(xticks=range(4), xticklabels=('A\n補正なし', 'B\nLiDAR', 'C\n画像か\nLiDAR', 'D\n誤差なし'), ylim=(0, 119), ylabel='割合 [%]', title='物理シミュレーション 各256本\n（高さの補正なし・以前の誤差モデル）'), a.legend(loc='upper left', ncol=2, fontsize=6.8)
    a = ax[1]
    M = ('A start only', 'B at 1.0 s', 'C at 0.5 s', 'D both')
    y = [b_[f'usual, C, {m}']['grasp'] for m in M]
    a.bar(range(4), y, width=.5, color='#b7d3f6', ec=BLUE, hatch='//')
    for i, v in enumerate(y):
        a.text(i, v + 1.5, f'{v:.1f}', ha='center', fontsize=7)
    a.set(xticks=range(4), xticklabels=('A\n高さの\n補正なし', 'B\n1.0秒前', 'C\n0.5秒前', 'D\n両方'), ylim=(0, 119), title='幾何と関数の見込み（物理なし）\n（天板の高さの誤差を入れた新しいモデル）')
    fig.tight_layout()
    save(fig, 'f17_results', dict(physics={n: {k: a_['rows'][n]['shares'][k] for k in ('grasp', 'contact_before')} for n in N}, geometry=dict(zip(M, y)), warning='左右は条件も計算方法も違うので比べない'))


def f17_height():
    z = J('height_see.json')['ways']
    fig, ax = plt.subplots(figsize=(4.9, 2.4))
    b = J('height_single.json')['rows']
    M = ('A start only', 'B at 1.0 s', 'C at 0.5 s', 'D both')
    v = [b[f'usual, C, {m}']['top_off_sd_mm'] for m in M]
    ax.bar(range(4), v, width=.5, color=BLUE)
    for i, x in enumerate(v):
        ax.text(i, x + .4, f'{x:.1f}', ha='center', fontsize=7.5)
    ax.set(xticks=range(4), xticklabels=('開始時だけ', '1.0秒前に更新', '0.5秒前に更新', '両方'), ylabel='軌道が前提とする天板の\n高さの誤差の標準偏差 [mm]', ylim=(0, max(v) * 1.2))
    save(fig, 'f17_height', dict(sd_mm=dict(zip(M, v)), note='仮定した誤差での計算。実測ではない'))


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n[:2] == 'f1' and callable(f) and (len(sys.argv) < 2 or sys.argv[1] in n):
            f()

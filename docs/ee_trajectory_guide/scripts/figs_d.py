"""第10〜14章の図。python figs_d.py [名前の一部]"""
from draw import *                                                           # noqa: F403
import guide_math as GM

NAMES_ = dict(main='側方から（1936）', front='正面から（1093）', behind='裏側から（858）', shortcut='近道（92）', failure='把持の失敗（179）')
TR = {k: get(f'trace_{k}') for k in NAMES_}
SE = {k: get(f'series_{k}') for k in NAMES_}
sc = lambda k: {a: np.array(v) if isinstance(v, list) else v for a, v in TR[k]['scene'].items()}
LOG = [json.loads(x) for x in open(RESULTS / 'n3_V8/log.jsonl')]


def f10_slowest():
    """最低速度：評価区間と報酬。1936番と、減速する動作（179番は失敗、92番）。"""
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.6), gridspec_kw=dict(width_ratios=(1.9, 1)))
    a, j, r = ax[0], TR['main']['judged'], SE['main']['real']
    v = np.hypot(*np.array(r['v'])[:, :2].T)
    t = .01 * np.arange(1, len(v) + 1)
    a.plot(t, v, color=BLUE, label='測った水平速度（1936番）')
    b, h, e = .01 * j['beam'], .01 * j['hold'], .01 * j['exit']
    a.axvspan(b - .5, h, color='#fde6dc', zorder=0), a.axvspan(h, e, color='#e4f5ed', zorder=0)
    a.axhline(.5, color=RED, lw=1, ls='--'), a.text(1.0, .42, '0.5 m/s（満点の速さ）', fontsize=7.2)
    i = int(np.argmin(np.where((t >= b - .5) & (t <= e + .0101), v, 9)))
    a.plot(t[i], v[i], 'o', color=INK, ms=5), a.annotate(f'最低 {v[i]:.2f} m/s', (t[i], v[i]), xytext=(-58, -22), textcoords='offset points', fontsize=7.5, arrowprops=dict(arrowstyle='-', lw=.6))
    for x, n, o in ((b, 'IR', 'right'), (h, '保持', 'left'), (e, '出口', 'center')):
        a.axvline(x, color=INK2, lw=.8), a.text(x, 1.53, n, fontsize=7.5, ha=o)
    a.set(xlabel='時刻 [s]', ylabel='水平速度 [m/s]', ylim=(0, 1.5), xlim=(0, 5.6)), a.text(b - .25, .08, '把持', ha='center', fontsize=7.5), a.text((h + e) / 2, .08, '離脱', ha='center', fontsize=7.5)
    a = ax[1]
    x = np.linspace(0, 1.3, 100)
    a.plot(x, .5 * np.clip(x / .5, 0, 1), color=BLUE), a.set(xlabel='区間の最低速度 [m/s]', ylabel='報酬の加点', title='把持が成功したとき', ylim=(0, .62))
    fig.tight_layout()
    save(fig, 'f10_slowest')


def f10_saturate():
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.9))
    x = np.linspace(0, 5, 200)
    for w, h, n, c, u in ((.4, 1., '後端の向き（秒）', BLUE, 0), (.2, .3, '近道・過剰進入（m）', ORANGE, 0), (.1, .5, '後退（m）', GREEN, 0)):
        ax[0].plot(x, -w * x / (x + h), color=c, label=f'{n}：重み {w}、半減 {h}')
    ax[0].set(xlabel='費用の元の値 x（秒または m）', ylabel='報酬', title='−W x /(x + h)'), ax[0].legend(loc='upper center', bbox_to_anchor=(.5, -.25))
    x = np.linspace(0, 200, 200)
    for w, h, n, c in ((.1, 50, '並進ジャーク', VIOLET), (.05, 25, 'Yaw＋Pitchのジャーク', YELLOW)):
        ax[1].plot(x, -w * x / (x + h), color=c, label=f'{n}：重み {w}、半減 {h}')
    ax[1].set(xlabel='ジャークの2乗の積分', title='滑らかさの項', ylim=(-.42, .02)), ax[1].legend(loc='upper center', bbox_to_anchor=(.5, -.25))
    fig.tight_layout()
    save(fig, 'f10_saturate')


def f10_rear():
    """後端の費用：机の縁の近くで、爪の向きが外向き法線を向くほど大きい。"""
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.5), gridspec_kw=dict(width_ratios=(1, 1, 1.15)))
    for a, y, n in ((ax[0], -90, '爪が机の奥を向く\n後端は外 → 費用 0'), (ax[1], 90, '爪が机の外を向く\n後端が机の上 → 費用 最大')):
        a.add_patch(Polygon([(-.5, -.5), (.5, -.5), (.5, 0), (-.5, 0)], fc=BOARD, ec='#c9b88f')), a.text(-.45, -.45, '机', fontsize=7.5)
        gripper(a, (0, -.03, np.radians(y)), scale=1.4)
        vec(a, (.3, 0), (0, .2), RED, 'n', off=(4, -4)), vec(a, (0, -.03), (0, .24 * np.sign(y)), VIOLET, 'f', off=(4, -4))
        a.set(xlim=(-.5, .5), ylim=(-.5, .45), aspect='equal', title=n), a.axis('off')
    a = ax[2]
    t, d = np.linspace(-180, 180, 181), np.linspace(-.2, .6, 81)
    Z = np.clip(1 - np.clip(d, 0, None) / .5, 0, 1)[:, None] * np.clip(np.cos(np.radians(t)), 0, None)[None] ** 2
    from matplotlib.colors import LinearSegmentedColormap
    q = a.pcolormesh(t, d, Z, cmap=LinearSegmentedColormap.from_list('b', ['#f4f8fe', '#6da7ec', '#184f95']), rasterized=True, shading='auto')
    a.axhline(0, color=INK, lw=.8, ls='--'), a.grid(False), fig.colorbar(q, ax=a, label='1秒あたりの費用')
    a.set(xlabel='f と n の角度 [度]', ylabel='縁からの距離 [m]\n（机の外が正）', xticks=(-180, -90, 0, 90, 180))
    fig.tight_layout()
    save(fig, 'f10_rear')


def f10_ways():
    """近道の費用：実際の2本（裏側から回り込んだ858番、近道した92番）と、数え方の模式図。"""
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 3.1), gridspec_kw=dict(width_ratios=(1, 1, 1.2), left=.07, right=.99, bottom=.25, top=.8, wspace=.3))
    for a, k in zip(ax, ('behind', 'shortcut')):
        s, w = sc(k), TR[k]['reward']['way']
        p = np.array(SE[k]['p'])
        t = np.array(SE[k]['t'])
        board(a, s), thing(a, s, r=.03)
        a.plot(p[:, 0], p[:, 1], color=MUTED, lw=1.1)
        q = (p[:, :2] - s['centre']) @ np.array([[np.cos(s['tyaw']), -np.sin(s['tyaw'])], [np.sin(s['tyaw']), np.cos(s['tyaw'])]])
        inside = (abs(q) < s['half']).all(1)
        for m, c, n in ((inside & (t <= TR[k]['tg']), BLUE, '把持の前に机の上'), (inside & (t > TR[k]['tg']), ORANGE, '把持の後に机の上')):
            a.plot(np.where(m, p[:, 0], np.nan), np.where(m, p[:, 1], np.nan), color=c, lw=2.6, label=n)
        a.set_title(f"{NAMES_[k]}\n節約 {w['saved']:.2f}＋把持前 {w['before']:.2f}\n＋把持後 {w['behind']:.2f} = {w['paid_m']:.2f} m", fontsize=7.5)
        c, r = s['centre'], max(s['half']) + .28
        same(a, (c[0] - r, c[0] + r), (c[1] - r, c[1] + r))
    ax[0].legend(loc='upper center', bbox_to_anchor=(1.1, -.2), ncol=2)
    a = ax[2]
    a.add_patch(Polygon([(0, 0), (1.2, 0), (1.2, .8), (0, .8)], fc=BOARD, ec='#c9b88f'))
    a.add_patch(Circle((.6, .06), .03, fc=OBJ, ec=INK, lw=.6, zorder=6))
    a.plot([.7, .6], [1.05, .06], color=BLUE, lw=1.8), a.plot([.69, .69, 1.24, 1.24, .6, .6], [.84, .84, .84, -.04, -.04, .03], color=GREEN, lw=1.5, ls='--')
    a.text(.52, .5, '机の上を\n横切る', ha='right', fontsize=7), a.text(1.28, .35, '縁に沿って\n回る', fontsize=7)
    a.plot([.15, .2, .35, .45], [-.15, .35, .35, -.15], color=ORANGE, lw=1.5), a.text(-.12, -.27, '奥へ入って同じ側へ戻る：\n節約0でも「深さ」を払う', fontsize=6.6, va='top')
    a.set(xlim=(-.15, 1.75), ylim=(-.62, 1.15), aspect='equal', title='数え方（模式図）'), a.axis('off')
    save(fig, 'f10_ways', {k: TR[k]['reward']['way'] for k in ('behind', 'shortcut')})


def f10_parts():
    """5本の動作の報酬の内訳。"""
    K = ('grasp', 'flow', 'rear', 'deep', 'back', 'jerk', 'yaw', 'time')
    N = ('把持 +1.1', '最低速度 +0.5', '後端の向き', '近道・過剰進入', '後退', '並進ジャーク', 'Yaw・Pitchジャーク', '時間')
    C = (BLUE, GREEN, RED, ORANGE, YELLOW, VIOLET, '#e87ba4', MUTED)
    fig, ax = plt.subplots(figsize=(6.9, 2.7))
    TS = TR | dict(slow=get('trace_slow'))
    N_ = {k: NAMES_[k] for k in ('main', 'front')} | dict(slow='遅い把持（3）') | {k: NAMES_[k] for k in ('behind', 'shortcut', 'failure')}
    for i, (k, n) in enumerate(N_.items()):
        p, up, dn = TS[k]['reward']['parts'], 0., 0.
        for a, c in zip(K, C):
            v = p[a]
            ax.barh(i, v, left=up if v > 0 else dn, color=c, height=.55, ec='w', lw=1.2, label=N[K.index(a)] if i == 0 else None)
            up, dn = up + max(v, 0), dn + min(v, 0)
        ax.text(1.68, i, f"合計 {TS[k]['reward']['total']:+.2f}", va='center', fontsize=8)
    ax.barh(6, -1.51, color='#c9c8c1', height=.55), ax.text(1.68, 6, '合計 −1.51', va='center', fontsize=8)
    ax.set(yticks=range(7), yticklabels=[*N_.values(), '制限を守れない計画'], xlim=(-1.6, 2.15), xlabel='報酬'), ax.axvline(0, color=INK2, lw=.8), ax.invert_yaxis(), ax.grid(axis='y', visible=False)
    ax.legend(loc='upper center', bbox_to_anchor=(.42, -.2), ncol=4)
    save(fig, 'f10_parts', {k: TS[k]['reward'] for k in N_})


def f11_one():
    fig, ax = canvas(6.9, 3.3, 100, 48)
    ax.text(0, 46, '(a) ふつうの逐次的な方策：刻みごとに観測 → 行動 → 報酬', fontsize=8.2, fontweight='bold')
    for i in range(4):
        x = 2 + i * 24
        a = box(ax, x, 33, 6, 8, f'$s_{i}$', 'data'), box(ax, x + 9, 33, 6, 8, f'$a_{i}$', 'learned'), box(ax, x + 18, 33, 5, 8, f'$r_{i}$', 'geom')
        arrow(ax, a[0]['r'], a[1]['l']), arrow(ax, a[1]['r'], a[2]['l'])
        if i:
            arrow(ax, (x - 1, 37), a[0]['l'])
    ax.text(50, 29.5, '報酬の和を最大化する。どの行動が効いたかを、割引・価値関数・GAE で配分する', ha='center', fontsize=7.5, color=INK2)
    ax.text(0, 24, '(b) 本研究：1回の方策出力で軌道全体を決め、最後まで実行して1つの報酬', fontsize=8.2, fontweight='bold')
    a, b, c, d, e = box(ax, 2, 9, 13, 11, '開始条件\n$s$', 'data'), box(ax, 21, 9, 15, 11, '行動 $a=(k,x)$\n37個の数', 'learned'), box(ax, 42, 9, 18, 11, '軌道 約4〜9秒\n400〜900 刻み', 'geom'), box(ax, 66, 9, 16, 11, '物理を最後\nまで実行', 'phys'), box(ax, 88, 9, 11, 11, '報酬 $R$\n（1つ）', 'geom')
    for p, q in ((a, b), (b, c), (c, d), (d, e)):
        arrow(ax, p['r'], q['l'])
    ax.text(50, 4.5, '次の状態はない（1手で終わる問題＝文脈付きバンディット）。割引・価値関数・GAE は使わない', ha='center', fontsize=7.5, color=INK2)
    key(ax, ('learned', 'geom', 'phys', 'data'), 2, -1)
    save(fig, 'f11_one')


def f11_clip():
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    r = np.linspace(0, 2, 300)
    for a, A, n in ((ax[0], 1, 'Advantage > 0（よかった動作）'), (ax[1], -1, 'Advantage < 0（悪かった動作）')):
        a.plot(r, r * A, color=MUTED, ls='--', lw=1.1, label='切る前 r·A'), a.plot(r, np.minimum(r * A, np.clip(r, .8, 1.2) * A), color=BLUE, label='最大化する量 min( r·A, clip(r)·A )')
        a.axvline(1, color=INK2, lw=.7, ls=':'), a.axvspan(.8, 1.2, color='#f0efec', zorder=0), a.set(xlabel='確率の比 r', title=n)
    ax[0].legend(loc='upper left', fontsize=6.8)
    fig.tight_layout()
    save(fig, 'f11_clip')


def f11_gradient():
    """方策勾配の直感：1次元ガウスで、よかった標本へ平均が動く（説明用の数値例）。"""
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
    x = np.linspace(-1.5, 1.5, 300)
    R = lambda q: np.exp(-((q - .5) / .4) ** 2)
    g = np.random.default_rng(3)
    s, m = .5, -.2
    q = g.normal(m, s, 8)
    A = R(q) - (R(q).sum() - R(q)) / 7
    n = m + .25 * np.mean(A * (q - m) / s ** 2)
    f = lambda m_: np.exp(-.5 * ((x - m_) / s) ** 2) / s / 2.5066
    a = ax[0]
    a.plot(x, R(x), color=GREEN, label='報酬（方策は知らない）'), a.plot(x, f(m), color=BLUE, label='方策の確率密度')
    a.scatter(q, R(q), c=[BLUE if v > 0 else ORANGE for v in A], zorder=5, s=28, ec='w'), a.legend(fontsize=6.8), a.set(title='8回引いて報酬を見る', xlabel='行動 x', ylim=(0, 1.45))
    a = ax[1]
    a.plot(x, f(m), color=MUTED, ls='--', label='更新の前'), a.plot(x, f(n), color=BLUE, label='更新の後'), a.legend(fontsize=6.8)
    for v, w in zip(q, A):
        a.annotate('', (v + np.sign(v - m) * np.sign(w) * .22 * abs(w) ** .5, -.08), (v, -.08), arrowprops=dict(arrowstyle='-|>', color=BLUE if w > 0 else ORANGE, lw=1.3), annotation_clip=False)
    a.set(title='よかった標本へ寄り、悪かった標本から離れる', xlabel='行動 x', ylim=(-.16, 1.15))
    fig.tight_layout()
    save(fig, 'f11_gradient', dict(note='説明用の仮の例。研究の結果ではない', x=q, reward=R(q), advantage=A, mean=m, new_mean=n, step=.25))


def f12_eight():
    e, w = get('eight'), get('eight_ways')
    s = {k: np.array(e[k]) if isinstance(e[k], list) else e[k] for k in ('obj', 'centre', 'tyaw', 'half', 'region', 'p0')}
    s['d'] = .04
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.3), gridspec_kw=dict(width_ratios=(1.15, 1)))
    a = ax[0]
    board(a, s), thing(a, s, r=.04), exit_(a, s)
    for i, q in enumerate(w['ways']):
        q = np.array(q)
        bad = not e['held'][i]
        a.plot(q[:, 0], q[:, 1], color=ORANGE if bad else BLUE, lw=1.8 if bad else 1, zorder=5 if bad else 4)
    a.plot(*s['p0'][:2], 'o', color=INK, ms=5), a.annotate('開始', s['p0'][:2], xytext=(6, 2), textcoords='offset points', fontsize=7.5)
    a.plot([], [], color=BLUE, label='把持できた7本'), a.plot([], [], color=ORANGE, label='失敗した1本（8番）'), a.legend(loc='upper center', bbox_to_anchor=(.5, -.2), ncol=2)
    same(a), a.set_title('同じ開始条件から引いた8本')
    a = ax[1]
    y = np.arange(8)
    a.barh(y + .2, e['reward'], height=.36, color=MUTED, label='報酬 R'), a.barh(y - .2, e['advantage'], height=.36, color=BLUE, label='Advantage A')
    a.axvline(0, color=INK2, lw=.8), a.set(yticks=y, yticklabels=[f'{i + 1}番' for i in y], xlim=(-1.9, 1.9)), a.invert_yaxis(), a.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2), a.grid(axis='y', visible=False)
    for i in y:
        a.text((e['advantage'][i] + .04) if e['advantage'][i] > 0 else e['advantage'][i] + .06, i - .2, f"{e['advantage'][i]:+.2f}", va='center', fontsize=6.8, color=INK if e['advantage'][i] > 0 else 'w')
    fig.tight_layout()
    save(fig, 'f12_eight')


def f12_ratio():
    e = get('eight')
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    r = np.array(e['ratio'])
    a, n = np.array(e['scaled']), np.array(e['advantage'])
    ax.axvspan(.8, 1.2, color='#f0efec', zorder=0), ax.axvline(1, color=INK2, lw=.7, ls=':'), ax.axhline(0, color=INK2, lw=.7)
    ax.scatter(r, a, color=[BLUE if x > 0 else ORANGE for x in n], s=30, zorder=4, ec='w')
    for i in range(8):
        ax.annotate(str(i + 1), (r[i], a[i]), xytext=(0, 6 if i != 7 else -12), textcoords='offset points', fontsize=7.5, ha='center')
    ax.set(xlabel='確率の比 r（21回目の更新の前後）', ylabel='正規化した Advantage', ylim=(-5.6, 1.9)), ax.text(1, -2.5, '切らない範囲\n0.8〜1.2', ha='center', fontsize=7.5)
    save(fig, 'f12_ratio')


def f13_curves():
    u = np.arange(1, 26)
    g = lambda f: np.array([f(q) for q in LOG], float)
    fig, ax = plt.subplots(2, 4, figsize=(6.9, 3.7), sharex=True)
    P = [('報酬（平均）', [(g(lambda q: q['all']['reward']), BLUE, None)]),
         ('割合 [%]', [(100 * g(lambda q: q['all']['strict_grasp']), BLUE, '把持'), (100 * g(lambda q: q['fine']), MUTED, '計画が成立'), (100 * g(lambda q: q['distribution']['until_the_exit']['never_below']['0.5']), GREEN, '出口まで0.5 m/s以上')]),
         ('最低速度の中央値 [m/s]', [(g(lambda q: q['distribution']['until_the_exit']['slowest'][2]), BLUE, None)]),
         ('近道の割合 [%]', [(100 * g(lambda q: q['ways']['short_cut']), BLUE, None)]),
         ('経由点の数 [%]', [(100 * g(lambda q: q['all']['kinds'][k]), c, f'{k}個') for k, c in ((0, BLUE), (1, ORANGE), (2, GREEN))]),
         ('|α| の中央値 [度]', [(g(lambda q: q['distribution']['alpha_size_deg'][2]), BLUE, None)]),
         ('Pitch の5・50・95%点 [度]', [(g(lambda q: q['distribution']['pitch_deg'][i]), c, None) for i, c in ((0, '#b7d3f6'), (2, BLUE), (4, '#b7d3f6'))]),
         ('1回の更新の KL', [(g(lambda q: q['update_']['kl']), BLUE, None)])]
    D = {}
    for a, (n, L) in zip(ax.flat, P):
        for v, c, l in L:
            a.plot(u, v, color=c, lw=1.4, label=l)
            D[f'{n} {l or ""}'.strip()] = v
        a.set_title(n, fontsize=8)
        if len(L) > 1 and L[0][2]:
            a.legend(fontsize=6, loc='center right', bbox_to_anchor=(1, .5 if '経由' in n else .58), framealpha=.85)
    ax[1, 3].axhline(.1, color=RED, lw=.9, ls='--'), ax[1, 3].set_ylim(0, .12)
    for a in ax[1]:
        a.set_xlabel('収集の回')
    fig.tight_layout()
    save(fig, 'f13_curves', D)


def f13_time():
    q = [json.loads(x) for x in open(CACHE / 'n3_rounds/seconds.jsonl')]
    K, N = ('physics', 'judgement', 'ppo', 'plans', 'rewards'), ('物理シミュレーション', '判定', 'PPOの更新', '行動・軌道の計算', '報酬')
    m = [float(np.mean([x[k] for x in q])) for k in K]
    n = [x['all'] for x in q]
    steps = [x['update_']['steps'] for x in LOG]
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.1))
    ax[0].barh(range(5), m, color=[ORANGE, MUTED, BLUE, MUTED, MUTED], height=.55), ax[0].set(yticks=range(5), yticklabels=N, xlabel='1回あたりの平均時間 [s]', xlim=(0, max(m) * 1.2)), ax[0].invert_yaxis(), ax[0].grid(axis='y', visible=False)
    for i, v in enumerate(m):
        ax[0].text(v + 2, i, f'{v:.2f} s', va='center', fontsize=7.5)
    ax[1].bar(range(1, 26), steps, color=BLUE, width=.7), ax[1].axhline(80, color=MUTED, lw=.9, ls='--'), ax[1].text(25.5, 81, '最大 80 歩', ha='right', fontsize=7.2), ax[1].set(xlabel='収集の回', title='KL の上限で止まるまでの更新の歩数', ylim=(0, 92))
    fig.tight_layout()
    save(fig, 'f13_time', dict(mean_seconds=dict(zip(K, m)), seconds_per_round=n, total_minutes=sum(n) / 60, steps=steps))
    print('total min', sum(n) / 60, m)


def f13_flow():
    fig, ax = canvas(5.6, 5.9, 100, 112)
    w = [('収集の回 u の開始条件 512個を読む\n対象物の配置を E0〜E3 に振り分ける（place.mixed）', 'data'), ('方策から 512×8 本の行動を引く\nそのときの乱数の状態も保存（Learner.propose）', 'learned'), ('軌道に変え、制限を判定（trajectory.plans）\n幾何の費用を計算（geometry.costs）', 'geom'), ('4,096 環境で同時に物理を実行（World.run）\n把持・保持・接触・速度を判定（judge5、leave）', 'phys'), ('報酬を計算してファイルに保存\n（reward、cache/n3_rounds/u.pt）', 'geom'), ('Advantage = 自分の報酬 − 同じ条件のほか7本の平均\n標準偏差で割る', 'geom'), ('1,024本ずつ勾配を計算し、Adam で1歩更新', 'learned')]
    y, B = 101, []
    for t, k in w:
        B.append(box(ax, 12, y, 70, 9.2, t, k, size=8))
        y -= 13.6
    for a, b in zip(B[:-1], B[1:]):
        arrow(ax, a['b'], b['t'])
    c = box(ax, 12, y - 3, 70, 9.2, '4,096本全体の平均 KL > 0.1 ？\n（または 20 周 = 80 歩に到達？）', 'geom', size=8)
    arrow(ax, B[-1]['b'], c['t'])
    path(ax, [c['l'], (4, c['l'][1]), (4, B[-1]['l'][1]), B[-1]['l']]), ax.text(2.5, c['l'][1] + 7, 'いいえ', rotation=90, fontsize=7.5, ha='center')
    path(ax, [c['r'], (94, c['r'][1]), (94, B[0]['r'][1]), B[0]['r']], color=BLUE), ax.text(96.5, 50, 'はい：次の収集へ（25回で終了）', rotation=90, fontsize=7.5, va='center', ha='center')
    key(ax, ('learned', 'geom', 'phys', 'data'), 0, -2)
    save(fig, 'f13_flow')


def _motion(k, name, big=True):
    s, H, T = sc(k), SE[k], TR[k]
    p, v, t, j = np.array(H['p']), np.array(H['v']), np.array(H['t']), T['judged']
    r = {a: np.array(b) for a, b in H['real'].items()}
    fig, ax = plt.subplots(2, 3, figsize=(6.9, 4.5), gridspec_kw=dict(width_ratios=(1.15, 1, 1)))
    a = ax[0, 0]
    board(a, s), thing(a, s, r=.03), exit_(a, s, text=None)
    a.plot(p[:, 0], p[:, 1], color=BLUE)
    for i in np.linspace(0, len(p) - 1, 12).astype(int):
        gripper(a, (*p[i, :2], p[i, 3]), scale=1., pitch=p[i, 4], alpha=.9, lw=.4)
    a.plot(r['obj'][:, 0], r['obj'][:, 1], color=OBJ, lw=1, ls='--'), a.plot(*p[0, :2], 'o', color=INK, ms=4.5)
    same(a), a.set_title('上から見た図')
    a = ax[0, 1]
    d = np.concatenate(([0], np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))))
    a.plot(d, p[:, 2], color=BLUE, label='TCP（計画）'), a.plot(d[:len(r['obj'])], r['obj'][:len(d), 2], color=OBJ, ls='--', label='対象物の中心'), a.axhline(s['top'], color='#c9b88f', lw=2)
    g = d[int(j['beam'])]
    a.axvline(g, color=RED, lw=.8), a.set(xlabel='進んだ距離 [m]', ylabel='高さ [m]', title='横から見た図（道のりに沿って）', ylim=(s['top'] - .12, None)), a.legend(fontsize=6.3, loc='upper left')
    a = ax[0, 2]
    a.plot(t, np.hypot(v[:, 0], v[:, 1]), color=BLUE, label='計画'), a.plot(.01 * np.arange(1, len(r['v']) + 1), np.hypot(r['v'][:, 0], r['v'][:, 1]), color=ORANGE, lw=.9, label='物理'), a.axhline(.5, color=MUTED, lw=.8, ls='--')
    a.set(title='水平速度 [m/s]', xlabel='時刻 [s]', ylim=(0, None)), a.legend(fontsize=6.3)
    a = ax[1, 0]
    way = np.degrees(np.unwrap(np.arctan2(v[:, 1], v[:, 0])))
    yw = np.degrees(p[:, 3])
    way += 360 * np.round((yw[int(100 * T['tg'])] - way[int(100 * T['tg'])]) / 360)
    a.plot(t, yw, color=VIOLET, label='爪の向き（Yaw）'), a.plot(t, way, color=BLUE, lw=1, label='進行方向'), a.plot(t, np.degrees(p[:, 4]), color=GREEN, label='Pitch')
    a.axvline(T['tg'], color=RED, lw=.8), a.set(title='角度 [度]', xlabel='時刻 [s]'), a.legend(fontsize=6.3)
    a = ax[1, 1]
    b = int(j['beam'])
    i = np.arange(max(b - 12, 0), min(b + 40, len(r['q'])))
    a.plot(10 * (i - b), 2000 * (r['q'][i].mean(1) + .0015), color=BLUE), a.axhline(1000 * s['d'], color=OBJ, ls='--', lw=1)
    for x, c in ((0, RED), (10 * (j['both'] - b), GREEN), (10 * (j['hold'] - b), VIOLET)):
        a.axvline(x, color=c, lw=.9)
    a.set(title='指の開口 [mm]（赤 IR、緑 両指接触、紫 保持）', xlabel='IR からの時間 [ms]', ylim=(0, 78)), a.title.set_fontsize(7.5)
    a = ax[1, 2]
    n = min(len(r['obj']), len(r['p']))
    i = np.arange(max(b - 30, 0), min(b + 130, n))
    a.plot(10 * (i - b), 1000 * (r['obj'][i, 2] - s['h'] / 2 - s['top']), color=OBJ, label='対象物の底'), a.axhline(0, color='#c9b88f', lw=2), a.axvline(0, color=RED, lw=.8)
    a.set(title='対象物の底の高さ（天板から）[mm]', xlabel='IR からの時間 [ms]'), a.title.set_fontsize(7.5)
    fig.tight_layout()
    save(fig, name)


def f14_main():
    _motion('main', 'f14_main')


def f14_front():
    _motion('front', 'f14_front')


def f14_behind():
    _motion('behind', 'f14_behind')


def f14_shortcut():
    _motion('shortcut', 'f14_shortcut')


def f14_failure():
    _motion('failure', 'f14_failure')


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n[:2] in ('f1',) and callable(f) and (len(sys.argv) < 2 or sys.argv[1] in n):
            f()

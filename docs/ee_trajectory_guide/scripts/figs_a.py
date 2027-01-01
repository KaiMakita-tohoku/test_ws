"""第1〜5章の図。python figs_a.py [名前の一部]"""
from draw import *                                                           # noqa: F403

M, H = get('trace_main'), get('series_main')
S = {k: np.array(v) if isinstance(v, list) else v for k, v in M['scene'].items()}
P, V = np.array(H['p']), np.array(H['v'])


def f01_stop():
    """止まる把持と通過しながらの把持。速度は概念図、把持側だけ実際の V8 の動作。"""
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.3), sharey=True)
    t = np.linspace(0, 9, 400)
    v = np.clip(np.minimum(t / .5, 1.2), 0, 1.2) * (t < 2.7) + (t >= 2.7) * np.clip(1.2 - (t - 2.7) * 1.5, 0, 1.2) + (t > 5.2) * np.clip((t - 5.2) * 1.5, 0, 1.2)
    ax[0].plot(t, np.minimum(v, 1.2), color=MUTED)
    ax[0].axvspan(3.5, 5.2, color='#f0efec', zorder=0)
    ax[0].text(4.35, .55, '停止して\n位置合わせ・把持', ha='center', fontsize=7.5)
    ax[0].set(title='止まる把持（説明用の概念図）', xlabel='時刻 [s]', ylabel='手先の水平速度 [m/s]', ylim=(0, 1.5))
    sp = np.hypot(V[:, 0], V[:, 1])
    ax[1].plot(H['t'], sp, color=BLUE)
    ax[1].axvline(M['tg'], color=ORANGE, lw=1)
    ax[1].text(M['tg'] - .08, .1, '把持\n1.13 m/s', ha='right', fontsize=7.5)
    ax[1].set(title='通過しながらの把持（V8の保存済み動作 1936番、計画）', xlabel='時刻 [s]')
    save(fig, 'f01_stop_and_pass')


def f01_roles():
    fig, ax = canvas(6.7, 2.5, 100, 40)
    a = box(ax, 1, 14, 17, 14, '環境の認識\n机・対象物・出口', 'data')
    b = box(ax, 25, 14, 22, 14, 'EE軌道の生成\n（本書の対象）\n位置・向き・速度', 'learned', bold=True)
    c = box(ax, 54, 14, 21, 14, '全身協調制御\n台車・昇降・アーム', 'future')
    d = box(ax, 82, 14, 17, 14, 'ロボットの動作', 'phys')
    for p, q in ((a, b), (b, c), (c, d)):
        arrow(ax, p['r'], q['l'])
    path(ax, [(90, 14), (90, 5), (36, 5), (36, 14)])
    ax.text(63, 1.6, 'IR・カメラ・LiDARによる修正（第17章）', ha='center', fontsize=7.5, color=INK2)
    ax.text(36, 31, '「どこを、どの向きに、\nどの速さで通るか」を決める', ha='center', fontsize=7.5, color=INK2)
    ax.text(64.5, 31, '「それを関節と車輪で\nどう実現するか」を決める', ha='center', fontsize=7.5, color=INK2)
    key(ax, ('learned', 'phys', 'data', 'future'), 2, -4, 25)
    save(fig, 'f01_roles')


def f02_overview():
    fig, ax = canvas(6.9, 8.4, 100, 130)
    T = lambda x, y, s, **k: ax.text(x, y, s, fontsize=7, color=INK2, **k)
    a = box(ax, 4, 119, 42, 8, '開始条件\nEEの状態、机、対象物、出口、最高速度', 'data')
    b = box(ax, 4, 106, 42, 8, '観測ベクトル o（52個）\nactor5.observe', 'geom')
    c = box(ax, 4, 92, 42, 9, 'Actor（2層の全結合、119,999個の重み）\nactor5.Actor', 'learned', bold=True)
    d = box(ax, 4, 78, 42, 9, '確率分布 π(k, x | o)\n経由点数 k：カテゴリ分布、x：37次元ガウス', 'learned')
    e = box(ax, 4, 64, 42, 9, '行動の決定\n学習中：乱数で引く　推論：最も確からしい1本', 'learned')
    f = box(ax, 4, 50, 42, 9, '軌道パラメータ\n位置・向き・速さ・高さ・Pitch（範囲へ変換）', 'geom')
    g = box(ax, 4, 36, 42, 9, '経由点・把持点・出口の節点\ntrajectory.knots', 'geom')
    h = box(ax, 4, 22, 42, 9, '5次スプラインと時間、運動制約の判定\nmotion.build', 'geom')
    i = box(ax, 4, 8, 42, 9, 'EE軌道（x, y, z, Yaw, Pitch の位置〜ジャーク）\n100 Hz の時系列', 'data', bold=True)
    for p, q in zip((a, b, c, d, e, f, g, h), (b, c, d, e, f, g, h, i)):
        arrow(ax, p['b'], q['t'])
    R = 56
    j = box(ax, R, 8, 41, 9, 'グリッパを IR センサが閉じる\n（方策は閉鎖を指令しない）', 'phys')
    k = box(ax, R, 24, 41, 9, '物理シミュレーション（PhysX、400 Hz）\nWorld.run', 'phys')
    l = box(ax, R, 40, 41, 9, '把持・保持・接触の判定\njudge5、leave', 'geom')
    m = box(ax, R, 56, 41, 9, '報酬 R（動作1本に1つ）\nreward.reward', 'geom')
    n = box(ax, R, 72, 41, 9, '同じ開始条件の8本と比べる\nAdvantage　actor5.advantage', 'geom')
    o = box(ax, R, 88, 41, 9, 'PPO による重みの更新\nactor5.update', 'learned')
    arrow(ax, i['r'], j['l'])
    for p, q in zip((j, k, l, m, n), (k, l, m, n, o)):
        arrow(ax, p['t'], q['b'])
    path(ax, [o['l'], (51, 92.5), (51, 96.5), (46, 96.5)], color=BLUE)
    T(51, 97.6, '新しい重み', ha='center')
    path(ax, [h['r'], (51, 26.5), (51, 62.5), (56, 62.5)])
    T(51, 46, '制限を守れない計画', va='center', ha='center', rotation=90, bbox=dict(fc='white', ec='none', pad=1))
    ax.add_patch(FancyBboxPatch((53, 20), 46.5, 79.5, boxstyle='round,pad=0,rounding_size=1.5', fc='none', ec=MUTED, lw=.9, ls=':'))
    T(76, 101.5, '学習のときだけ行う処理', ha='center')
    T(25, 129, '推論でも学習でも行う処理', ha='center')
    key(ax, ('learned', 'geom', 'phys', 'data'), 2, 1, 25)
    save(fig, 'f02_overview')


def f02_training():
    fig, ax = canvas(6.9, 3.9, 100, 58)
    a = box(ax, 1, 42, 19, 12, '512 個の開始条件\n対象物の配置 E0〜E3', 'data')
    b = box(ax, 27, 42, 19, 12, '各条件で 8 本を引く\n512 × 8 = 4,096 本', 'learned')
    c = box(ax, 53, 42, 20, 12, '4,096 本の軌道\n制限の判定', 'geom')
    d = box(ax, 80, 42, 19, 12, '同時に物理実行\n約 140 秒', 'phys')
    e = box(ax, 80, 18, 19, 12, '報酬 R\n（1本に1つ）', 'geom')
    f = box(ax, 53, 18, 20, 12, 'ほかの7本の平均を\n引く → Advantage', 'geom')
    g = box(ax, 27, 18, 19, 12, 'PPO\n最大 80 歩、KL で停止', 'learned')
    h = box(ax, 1, 18, 19, 12, '重みを保存\n25 回で終了', 'data')
    for p, q in ((a, b), (b, c), (c, d)):
        arrow(ax, p['r'], q['l'])
    arrow(ax, d['b'], e['t'])
    for p, q in ((e, f), (f, g), (g, h)):
        arrow(ax, p['l'], q['r'])
    arrow(ax, h['t'], a['b'], '次の回', dx=1, dy=-1, ha='left')
    arrow(ax, g['t'], b['b'], '新しい方策', dx=1, dy=-1, ha='left', color=BLUE)
    ax.text(50, 9, '1回の更新 = 4,096 本の動作、25 回で 102,400 本（V8 の本学習 n3）', ha='center', fontsize=8)
    key(ax, ('learned', 'geom', 'phys', 'data'), 2, 1, 25)
    save(fig, 'f02_training')


def f02_inference():
    fig, ax = canvas(6.9, 2.5, 100, 34)
    w = [('開始条件\n（推定値）', 'data', 12), ('観測\n52 個', 'geom', 10), ('Actor', 'learned', 10), ('最も確からしい\n k と平均 x', 'learned', 16), ('節点と\n5次曲線', 'geom', 12), ('EE軌道\n100 Hz', 'data', 12), ('IR で閉鎖', 'phys', 11)]
    x, last = 1, None
    for t, k, n in w:
        b = box(ax, x, 15, n, 11, t, k, size=7.5)
        if last:
            arrow(ax, last['r'], b['l'])
        last, x = b, x + n + 2.6
    ax.text(50, 30, '乱数・報酬・物理シミュレーションは使わない。1 本の計画に GPU で約 20 ms', ha='center', fontsize=8)
    ax.text(50, 9, '出発時に1回だけ実行する。途中で計画が制限を満たさない（fine = 偽）ときは、その軌道を実行しない', ha='center', fontsize=7.5, color=INK2)
    key(ax, ('learned', 'geom', 'phys', 'data'), 2, 1, 25)
    save(fig, 'f02_inference')


def f02_correction():
    fig, ax = canvas(6.9, 3.5, 100, 50)
    a = box(ax, 1, 34, 18, 10, 'LiDAR の初期推定\n（机・対象物・高さ）', 'phys', size=7.5)
    b = box(ax, 24, 34, 14, 10, 'V8\n（1回だけ）', 'learned', bold=True)
    c = box(ax, 43, 34, 16, 10, '元の EE 軌道', 'data')
    d = box(ax, 64, 34, 16, 10, '補正 1.0→0.5秒前\n横 ≤40、高さ ≤30 mm', 'later', size=7)
    e = box(ax, 83.5, 34, 15.5, 10, '補正 0.5→0.05秒前\n横 ≤20、高さ ≤15 mm', 'later', size=6.6)
    f = box(ax, 64, 14, 16, 10, '手首 RGB\n（写れば横の位置）', 'phys', size=7.5)
    g = box(ax, 43, 14, 16, 10, 'LiDAR の再推定\n（位置・高さ）', 'phys', size=7.5)
    h = box(ax, 83.5, 14, 15.5, 10, 'IR が反応\n→ 閉鎖', 'phys', size=7.5)
    for p, q in ((a, b), (b, c), (c, d), (d, e)):
        arrow(ax, p['r'], q['l'])
    arrow(ax, f['t'], d['b']), arrow(ax, (59, 21), (66, 34)), arrow(ax, e['b'], h['t'])
    path(ax, [(78, 24), (78, 29), (86, 29), (86, 34)])
    ax.text(1, 8, 'V8 の正式評価（第16章）には、緑の補正は含まれない。補正は真値との誤差を仮定した別の計算・物理確認（第17章）。', fontsize=7.5)
    key(ax, ('learned', 'later', 'phys', 'data'), 2, 1, 25)
    save(fig, 'f02_correction')


def f02_files():
    fig, ax = canvas(6.9, 5.6, 100, 84)
    F = lambda x, y, w, t, k='geom', h=7.4: box(ax, x, y, w, h, t, k, size=6.8)
    ax.text(0, 81, 'ee_field_rl（V8 本体）', fontsize=8, fontweight='bold')
    tr = F(1, 70, 20, 'train.py\nlearn / Learner / World', 'learned')
    po = F(27, 70, 20, 'policy.py\nactor / load', 'learned')
    tj = F(53, 70, 20, 'trajectory.py\nknots / plans / used')
    fi = F(79, 70, 20, 'final.py\nplans / phys / table')
    rw = F(1, 57, 14, 'reward.py')
    lv = F(17, 57, 14, 'leave.py\nflow')
    sc = F(33, 57, 14, 'shortcut.py\nmeasure / cost')
    pl = F(49, 57, 14, 'place.py\nmixed')
    ol = F(65, 57, 14, 'outline.py\n机の輪郭')
    ph = F(81, 57, 18, 'physics.py\nmake / advance', 'phys')
    ax.text(0, 51.5, 'ee_geometry_rl（g1〜g3 から続く共通部分）', fontsize=8, fontweight='bold')
    gc = F(1, 41, 18, 'config.py\n重み・PPOの設定')
    gr = F(21, 41, 18, 'reward.py\n共通の報酬項')
    gg = F(41, 41, 18, 'geometry.py\n後端・後退の費用')
    gt = F(61, 41, 18, 'trajectory.py\nto_plan / Pitch / build')
    gn = F(81, 41, 18, 'train.py\nfigures / tiled')
    ax.text(0, 35.5, 'ee_motion（1回の行動＝軌道全体、の土台）', fontsize=8, fontweight='bold')
    a5 = F(1, 25, 18, 'actor5.py\nobserve / Actor / update', 'learned')
    mo = F(21, 25, 18, 'motion.py\nquintic / build')
    t5 = F(41, 25, 18, 'train5.py\nWorld.run', 'phys')
    s5 = F(61, 25, 18, 'sim5.py\nPhysX の場面', 'phys')
    j5 = F(81, 25, 18, 'judge5.py\n把持の判定')
    ax.text(0, 19.5, 'ee_grasp_field ／ ee_trajectory_isaac（グリッパと把持可能領域）', fontsize=8, fontweight='bold')
    cr = F(1, 9, 23, 'ee_grasp_field/crank.py\nモータとクランク', 'phys')
    si = F(27, 9, 23, 'ee_grasp_field/sim.py\n閉鎖の型（GRIPS）', 'phys')
    gp = F(53, 9, 22, 'ee_trajectory_isaac/gripper.py\nIR・自動閉鎖', 'phys')
    ex = F(77, 9, 22, 'ee_grasp_field/explore\n把持可能領域の探索')
    for a, b in ((tr['r'], po['l']), (po['r'], tj['l']), (fi['l'], tj['r'])):
        arrow(ax, a, b)
    key(ax, ('learned', 'geom', 'phys'), 2, 1, 33)
    save(fig, 'f02_files')


def f03_top():
    """実際の動作（1936番）の把持の瞬間。座標系と角度。"""
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.5), gridspec_kw=dict(width_ratios=(1.25, 1)))
    a = ax[0]
    board(a, S), a.text(-.32, .05, '机', fontsize=8), thing(a, S, r=.05), exit_(a, S, text=None), a.text(1.78, -.75, '出口', fontsize=7.5)
    a.plot(P[:, 0], P[:, 1], color=BLUE, zorder=4)
    a.plot(*P[0, :2], 'o', color=INK, ms=5, zorder=6)
    a.annotate('開始 p0', P[0, :2], xytext=(4, 7), textcoords='offset points', fontsize=8)
    vec(a, (-2.6, -1.1), (.55, 0), INK, 'x'), vec(a, (-2.6, -1.1), (0, .55), INK, 'y')
    a.text(-2.6, -1.38, '世界座標系', fontsize=7.5)
    u = np.array([np.cos(S['tyaw']), np.sin(S['tyaw'])])
    vec(a, S['centre'], .38 * u, MUTED, 'x_b', off=(2, -10)), vec(a, S['centre'], .38 * np.array([-u[1], u[0]]), MUTED, 'y_b', off=(4, -4))
    b = M['observation']['bearing']
    vec(a, S['obj'][:2], .9 * np.array([np.cos(b), np.sin(b)]), VIOLET, '観測の x軸\n（対象物→開始）', off=(-75, -24))
    same(a, (-2.9, 2.3), (-1.5, 2.6))
    a.set_title('場面全体（上から見た図）')
    a = ax[1]
    g = M['knots']['notes']
    board(a, S), thing(a, S)
    q = np.array([*g['place_g'], g['yaw_g']])
    gripper(a, q, pitch=M['pitch']['grasp'])
    o = q[:2]
    a.plot(*o, 'o', color=INK, ms=3.5, zorder=9), a.annotate('TCP', o, xytext=(5, 4), textcoords='offset points', fontsize=8, zorder=9)
    f, e = np.array([np.cos(q[2]), np.sin(q[2])]), np.array([np.cos(g['head']), np.sin(g['head'])])
    vec(a, o, .105 * f, VIOLET, '爪の向き f（Yaw）', off=(-28, -12)), vec(a, o, .105 * e, BLUE, '進行方向 e', off=(-2, -12))
    vec(a, o, .075 * np.array([-e[1], e[0]]), GREEN, '進行方向の左 $e_L$', off=(-40, 6))
    arc(a, o, .06, q[2], g['head'], 'α')
    vec(a, S['obj'][:2] + .11 * S['edge_n'] - .0, .07 * S['edge_n'], RED, '机の縁の\n外向き法線 n', off=(-10, 5))
    same(a, (.12, .47), (.62, .96))
    a.set_title('把持の瞬間（拡大、α = +36.2°）')
    fig.tight_layout()
    save(fig, 'f03_frames_top')


def f03_3d():
    fig = plt.figure(figsize=(6.6, 3.9))
    ax = fig.add_subplot(projection='3d', computed_zorder=False)
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    q = rect(S['centre'], S['tyaw'], S['half'])
    lo, hi = S['top'] - S['thick'], S['top']
    faces = [np.c_[q, np.full(4, hi)], np.c_[q, np.full(4, lo)]] + [np.array([[*q[i], lo], [*q[(i + 1) % 4], lo], [*q[(i + 1) % 4], hi], [*q[i], hi]]) for i in range(4)]
    ax.add_collection3d(Poly3DCollection(faces, fc=BOARD, ec='#c9b88f', lw=.6, alpha=.9))
    th, z = np.meshgrid(np.linspace(0, 2 * np.pi, 20), [hi, hi + S['h']])
    ax.plot_surface(S['obj'][0] + .03 * np.cos(th), S['obj'][1] + .03 * np.sin(th), z, color=OBJ, shade=False)
    ax.plot(*P[:, :3].T, color=BLUE, lw=1.6)
    ax.plot(P[:, 0], P[:, 1], np.zeros(len(P)), color=MUTED, lw=.8, ls=':')
    for k in range(0, len(P), 55):
        R = _rot(P[k, 3], P[k, 4])
        for c, a in ((RED, 0), (GREEN, 1), (VIOLET, 2)):
            ax.plot(*np.stack((P[k, :3], P[k, :3] + .17 * R[:, a])).T, color=c, lw=1.1)
    for c, a, n in ((RED, 0, 'x'), (GREEN, 1, 'y'), (VIOLET, 2, 'z')):
        d = np.zeros(3)
        d[a] = .5
        ax.plot(*np.stack((np.array([-2.4, -1, 0]), np.array([-2.4, -1, 0]) + d)).T, color=c, lw=2)
        ax.text(*(np.array([-2.4, -1, 0]) + 1.15 * d), n, fontsize=8)
    ax.text(*(P[0, :3] + [0, 0, .12]), '開始', fontsize=8), ax.text(S['region'][0], S['region'][1], 1.1, '出口', fontsize=8), ax.text(S['obj'][0], S['obj'][1] + .1, 1.02, '対象物', fontsize=8)
    ax.set(xlim=(-2.5, 2), ylim=(-1.3, 2.3), zlim=(0, 1.3), xlabel='x [m]', ylabel='y [m]', zlabel='z [m]')
    ax.set_box_aspect((4.5, 3.6, 1.5), zoom=1.15)
    ax.view_init(28, -115)
    ax.set_title('1936番の動作。短い3本の線はTCP座標系（赤 x：爪の向き、緑 y：左、紫 z：上）', y=.98, fontsize=8)
    save(fig, 'f03_3d')


def _rot(y, p):
    c, s, d, e = np.cos(y), np.sin(y), np.cos(p), np.sin(p)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[d, 0, e], [0, 1, 0], [-e, 0, d]])


def f03_pitch():
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.3), gridspec_kw=dict(width_ratios=(1.3, 1)))
    a = ax[0]
    for k, (x, p) in enumerate(((0, 0), (.3, 15), (.6, 30))):
        r = np.radians(p)
        d, n = np.array([np.cos(r), -np.sin(r)]), np.array([np.sin(r), np.cos(r)])
        o = np.array([x, .1])
        body = [o - .115 * d + .03 * n, o + .0375 * d + .014 * n, o + .0375 * d - .014 * n, o - .115 * d - .03 * n]
        a.add_patch(Polygon(body, closed=True, fc='#d9d8d2', ec=INK2, lw=.8))
        a.plot(*o, 'o', color=INK, ms=3)
        vec(a, o, .1 * d, VIOLET)
        a.plot([x - .02, x + .13], [.1, .1], color=MUTED, lw=.7, ls='--')
        a.text(x, .2, f'Pitch θ = {p}°', ha='center', fontsize=8)
    a.axhspan(-.02, .0, color='#c9b88f'), a.text(-.12, -.055, '天板', fontsize=7.5)
    a.set(xlim=(-.15, .78), ylim=(-.08, .25), aspect='equal')
    a.axis('off')
    a.set_title('Pitch > 0：指先が下（横から見た図）')
    a = ax[1]
    x = np.linspace(-540, 540, 1081)
    a.plot(x, x, color=MUTED, lw=1, label='角度そのもの'), a.plot(x, np.where(abs(np.gradient((x + 180) % 360 - 180)) < 2, (x + 180) % 360 - 180, np.nan), color=BLUE, label='折り返した角度 wrap')
    a.set(xlabel='元の角度 [度]', ylabel='表示する角度 [度]', xticks=(-540, -360, -180, 0, 180, 360, 540), yticks=(-180, 0, 180), ylim=(-260, 260))
    a.legend(loc='upper center', bbox_to_anchor=(.5, -.28), ncol=2), a.set_title('角度の折り返し')
    fig.tight_layout()
    save(fig, 'f03_pitch_wrap')


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('f0') and callable(f) and (len(sys.argv) < 2 or sys.argv[1] in n):
            f()

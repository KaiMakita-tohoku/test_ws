"""図の部品：流れ図の箱と矢印、机・対象物・グリッパの絵。色の意味は common.py で固定。"""
from common import *                                                         # noqa: F403
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

FILL = {'learned': ('#dbe8fa', BLUE), 'geom': ('#efeeea', MUTED), 'phys': ('#fde6dc', ORANGE), 'data': ('#ffffff', INK2), 'later': ('#e4f5ed', GREEN), 'future': ('#ffffff', MUTED)}
NAMES = {'learned': '学習で決まる（Actor）', 'geom': '式・規則で決まる', 'phys': '物理シミュレーション・実機', 'data': 'データ', 'later': 'V8の後に加えた補正', 'future': '将来（未実装）'}


def canvas(w, h, xmax=100, ymax=100):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, xmax), ylim=(0, ymax))
    ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, text, kind='geom', size=8, bold=False, dash=False):
    """左下 (x, y)、幅、高さ。-> 中心と辺の中点を返す"""
    f, e = FILL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=f, ec=e, lw=1.1, ls='--' if dash or kind == 'future' else '-', zorder=3))
    t = ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, zorder=4, fontweight='bold' if bold else 'normal', linespacing=1.35)
    r = ax.figure.canvas.get_renderer()
    (x0, y0), (x1, y1) = ax.transData.transform([(x, y), (x + w, y + h)])
    b = t.get_window_extent(r)
    t.set_fontsize(size * min(1, .93 * (x1 - x0) / b.width, .9 * (y1 - y0) / b.height))      # 箱に収める
    return dict(c=(x + w / 2, y + h / 2), l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y + h), b=(x + w / 2, y))


def arrow(ax, a, b, text=None, color=INK2, rad=0., dx=0, dy=1.2, size=7, ls='-', ha='center'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=9, lw=1.1, color=color, connectionstyle=f'arc3,rad={rad}', shrinkA=1, shrinkB=1, zorder=2, ls=ls))
    if text:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, text, ha=ha, va='bottom', fontsize=size, color=INK2, zorder=5)


def path(ax, pts, **k):
    """折れ線の矢印"""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot(*zip(a, b), color=k.get('color', INK2), lw=1.1, zorder=2, ls=k.get('ls', '-'))
    arrow(ax, pts[-2], pts[-1], color=k.get('color', INK2), ls=k.get('ls', '-'))


def key(ax, kinds, x=0, y=-3, step=0, size=7):
    r, inv = ax.figure.canvas.get_renderer(), ax.transData.inverted()
    for k in kinds:
        f, e = FILL[k]
        ax.add_patch(FancyBboxPatch((x, y), 2.6, 2.6, boxstyle='round,pad=0,rounding_size=.5', fc=f, ec=e, lw=1, ls='--' if k == 'future' else '-', clip_on=False, zorder=3))
        t = ax.text(x + 3.6, y + 1.3, NAMES[k], fontsize=size, va='center', clip_on=False)
        b = t.get_window_extent(r)
        x = inv.transform((b.x1, 0))[0] + 3


# ------------------------------------------------------------------ 場面
def board(ax, s, alpha=1., label=None):
    q = rect(s['centre'], s['tyaw'], s['half'])
    ax.add_patch(Polygon(q, closed=True, fc=BOARD, ec='#c9b88f', lw=1, zorder=1, alpha=alpha))
    if label:
        ax.text(*s['centre'], label, ha='center', va='center', fontsize=7.5, color=INK2, zorder=2)


def thing(ax, s, zorder=6, r=None):
    ax.add_patch(Circle(s['obj'][:2], (s['d'] / 2) if r is None else r, fc=OBJ, ec=INK, lw=.6, zorder=zorder))


def exit_(ax, s, zorder=2, text='出口'):
    ax.add_patch(Circle(s['region'], .15, fc='none', ec=GREEN, lw=1.2, ls='--', zorder=zorder))
    if text:
        ax.annotate(text, s['region'], xytext=(0, 12), textcoords='offset points', ha='center', fontsize=7.5, color=INK2)


def gripper_outline(q=.034388, pitch=0.):
    """上から見た爪2本と本体の輪郭（TCP座標、m）。爪の寸法は実装の定数、本体は代表点の包絡。"""
    x0, x1, y = .0701 - .1076, .1451 - .1076, .0015 + q
    c = np.cos(pitch)
    f = lambda a, b: np.array([[x0 * c, a], [x1 * c, a], [x1 * c, b], [x0 * c, b]])
    body = np.array([[-.115, -.045], [x0, -.045], [x0, .045], [-.115, .045]]) * [c, 1]
    return f(y, y + .024), f(-y, -y - .024), body


def gripper(ax, p, scale=1., q=.034388, alpha=1., zorder=5, color=INK2, pitch=0., lw=.7, fill=True):
    """p: x, y, yaw"""
    c, s = np.cos(p[2]), np.sin(p[2])
    for k, a in enumerate(gripper_outline(q, pitch)):
        b = np.asarray(p[:2]) + scale * np.stack((c * a[:, 0] - s * a[:, 1], s * a[:, 0] + c * a[:, 1]), 1)
        ax.add_patch(Polygon(b, closed=True, fc=('#d9d8d2' if k == 2 else '#b8b7b0') if fill else 'none', ec=color, lw=lw, alpha=alpha, zorder=zorder))


def vec(ax, a, d, color, text=None, lw=1.6, off=(4, 4), size=8, zorder=8, ms=10, ls='-'):
    ax.add_patch(FancyArrowPatch(a, np.asarray(a) + d, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=zorder, ls=ls))
    if text:
        ax.annotate(text, np.asarray(a) + d, xytext=off, textcoords='offset points', fontsize=size, color=INK, zorder=zorder)


def arc(ax, c, r, a, b, text=None, color=INK, tr=1.25, size=8.5):
    t = np.linspace(a, b, 60)
    ax.plot(c[0] + r * np.cos(t), c[1] + r * np.sin(t), color=color, lw=1, zorder=8)
    if text:
        m = (a + b) / 2
        ax.text(c[0] + tr * r * np.cos(m), c[1] + tr * r * np.sin(m), text, ha='center', va='center', fontsize=size, zorder=9)


def same(ax, x=None, y=None, unit_='m'):
    ax.set_aspect('equal')
    ax.set(xlabel=f'x [{unit_}]', ylabel=f'y [{unit_}]')
    if x:
        ax.set_xlim(*x)
    if y:
        ax.set_ylim(*y)

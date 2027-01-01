"""解説資料の共通部分：場所、保存済み結果の読み込み、図の体裁、図とデータの保存。

研究のコード・モデル・結果は読むだけで、書き込みは docs/ee_trajectory_guide の中だけに行う。
保存済みの軌道・物理結果・重みは Git 管理外（src/*/cache）なので、図の再作成はこの端末でだけできる。
図の数値は figures/data/*.json にも保存してあり、キャッシュがなくても確認できる。"""
import json
import sys
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1]
ROOT = GUIDE.parents[1]
SRC = ROOT / 'src'
CACHE, RESULTS = SRC / 'ee_field_rl/cache', SRC / 'ee_field_rl/results'
FIG, DATA = GUIDE / 'figures', GUIDE / 'figures/data'
sys.path[:0] = [str(SRC)]

import matplotlib                                                            # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                              # noqa: E402
import numpy as np                                                           # noqa: E402

# 色は意味で固定する（全章で同じ）
BLUE, ORANGE, GREEN, YELLOW, VIOLET, RED = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#4a3aa7', '#e34948'
INK, INK2, MUTED, GRID, BOARD, OBJ = '#1f1f1e', '#52514e', '#8a8983', '#e3e2dd', '#efe6d6', '#b98a3e'
LEARNED, GEOM, PHYS = BLUE, MUTED, ORANGE                                     # 学習で決まる / 幾何・規則 / 物理
plt.rcParams.update({
    'font.family': 'Noto Sans CJK JP', 'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5, 'legend.fontsize': 7.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.6, 'legend.frameon': False, 'svg.fonttype': 'path', 'mathtext.fontset': 'cm', 'figure.dpi': 110, 'axes.unicode_minus': False})


def plain(x):
    """保存できる形にする（小数は有効7桁）。"""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return float(f'{float(x):.7g}') if np.isfinite(x) else None
    return int(x) if isinstance(x, np.integer) else x


def put(name, data):
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f'{name}.json').write_text(json.dumps(plain(data), ensure_ascii=False, indent=None, separators=(',', ':')))


def get(name):
    return json.loads((DATA / f'{name}.json').read_text())


def save(fig, name, data=None):
    """figures/NAME.svg と、数値があれば figures/data/NAME.json。"""
    fig.savefig(FIG / f'{name}.svg', bbox_inches='tight', pad_inches=.04, metadata={'Date': None})
    plt.close(fig)
    if data is not None:
        put(name, data)
    print('figure', name)


def rect(centre, yaw, half):
    """矩形の4隅 [4, 2]。"""
    c, s = np.cos(yaw), np.sin(yaw)
    k = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * np.asarray(half)
    return np.asarray(centre) + np.stack((c * k[:, 0] - s * k[:, 1], s * k[:, 0] + c * k[:, 1]), 1)

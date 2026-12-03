"""Append v12 evidence while keeping all existing notebook cells intact."""
import base64,hashlib,json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
path=root/'planar_grasp_research_history.ipynb'
nb=json.loads(path.read_text())
assert not any(c.get('id','').startswith('v12-') for c in nb['cells'])
old=list(nb['cells'])
def checksum(cells):
    return hashlib.sha256(json.dumps(cells,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def cell(kind,source,outputs=None):
    row=dict(id=f'v12-{len(nb["cells"])-len(old)}',cell_type=kind,metadata={},source=source.splitlines(True))
    if kind=='code':row.update(execution_count=1,outputs=outputs or [])
    nb['cells'].append(row)
data=root/'reward_redesign_v12'
cell('markdown','''## v12 報酬と探索方式の独立比較

v11は継続と離脱の全seed比較が最大15/20で、18/20に届かなかった。一方、範囲外を狙った分岐で実範囲外は2/20しかなかった。v12では意図と実動作を分け、全seedの結果と実動作別を併記した。CPU順位のみでGPU比較を排除しない。

独立ガウスは各stepでサンプルする。gSDEは状態の潜在特徴にノイズ行列を掛け、4 step（0.4秒）ごとにその行列を更新する。固定ノイズの間も状態が変化すれば行動は変わる。ガウスとgSDEは両方を新規初期化し、評価は決定論的に行う。

| 条件 | 報酬 | 探索 |
|---|---|---|
| V12-A | Record-positive | 独立ガウス |
| V12-B | Record-positive | gSDE 4 step |
| V12-C | Record-positive＋乖離 | 独立ガウス |
| V12-D | Record-positive＋乖離 | gSDE 4 step |

乖離は `−0.5 × max(0, d−best−0.20) × h`。距離は把持範囲までの距離で統一。v11の把持距離の乖離グリッドで、短い退避の評価の変化を抑えながら長い離脱との差を広げた比較的弱い設定。学習後の結果は未取得。

CPUで4条件各512遷移・1更新、回帰48件。gSDE再サンプルをstep 0・4で確認。共通重みは全4条件で一致。GPU条件は各65,536遷移・64×64・16更新、32,768と65,536で共通20 seed。衝突だけでなく、速度、離脱、到達半径、指間進入、IR、移動把持、搬送を4辺の比較で追跡する。GPU学習は未実行。
''')
d=json.loads((data/'reward_validation.json').read_text())
summary=d['comparisons']['branch_leave']
mini={key:dict(all_seeds=value['all_seeds'],actual_motion=value['actual_motion'])
      for key,value in summary.items()}
cell('code','V12_BRANCH='+repr(mini)+'\nV12_BRANCH')
for name in ('branch_reward_comparison.png','exploration_autocorrelation.png'):
    b64=base64.b64encode((data/'figures'/name).read_bytes()).decode()
    cell('code',f"from IPython.display import display,Image\ndisplay(Image(data=__import__('base64').b64decode({b64!r})))",
         [dict(output_type='display_data',data={'image/png':b64},metadata={})])
cell('markdown','原資料は `reward_redesign_v12/reward_validation.json`、`validation/V12-*/`、`v11_selection_analysis.md`、`exploration_analysis.md`。以後のGPU結果は別セルに実験ID・学習seed・評価seedを記載して追加する。')
assert nb['cells'][:len(old)]==old
path.write_text(json.dumps(nb,ensure_ascii=False))
r=dict(previous_cells=len(old),previous_cells_sha256=checksum(old),added_cells=len(nb['cells'])-len(old),
       verified_previous_cells_unchanged=checksum(nb['cells'][:len(old)])==checksum(old))
(root/'manifests'/'history_v12_append.json').write_text(json.dumps(r,indent=2))
print(r)

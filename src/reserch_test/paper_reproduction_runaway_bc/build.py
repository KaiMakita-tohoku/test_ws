"""Generate the "grasp and drive away" variants of B-I-Auto-v6 and C-IR-Auto-Forward-v4 (sources unchanged).

User instructions 2026-12-19: "とったまま走り去って欲しい", "Cと同じだけどもっと走り去るスケールは
大きくして欲しい。他も今後は同様にして", reward = before/after difference of the distance driven
away, "B,Cの走り去る版を作って". A is in paper_reproduction_a_runaway (same rule and values).
Success for both: held, base >= RUNAWAY_DISTANCE (1.5 m; C used 0.75) from where it was at the
grasp (grasp_base), and base-to-pickup-table clearance >= RUNAWAY_CLEARANCE (0.2 m, as C).
B, C and A share the geometry (workspace x -3..5, y -4..3; pickup table centre (0.15, 0)).
 - B (from B-I-Auto-v6, B_I_AUTO_V6_RUNAWAY): success replaced (was held 2 s and the object 0.15 m
   from the guide); potential RUNAWAY_PROGRESS*[held]*min(d, D)/D (10) added to the second shaping
   component; success bonus RUNAWAY_SUCCESS_BONUS (20, as A's success_bonus; B had none) in the
   fifth component (zero in v6). B is limited to 15 s, 1 m/s, forward only.
 - C (from C-IR-Auto-Forward-v4 at STEP_DISTANCE_WEIGHT 0.3, C_IR_AUTO_FORWARD_V4_RUNAWAY): the
   retreat distance 0.75 -> 1.5 m. C already pays the retreat as a potential (5*(0.99*Phi'-Phi),
   Phi = min(d/D, clearance/0.2)) and a bonus of 10; these stay.
Everything else (approach and grasp rewards, penalties, observations, actions, PPO, physics) is
unchanged. Fixtures of the old rules run in LEGACY_MODE; smoke, checkpoint, graph and statistics
checks run in the new mode.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGETS = {
    'B': ('reproduction_B_fastgrasp_inequality_auto_v6_fast_gpu.ipynb', 'reproduction_B_fastgrasp_inequality_auto_v6_runaway_fast_gpu.ipynb'),
    'C': ('reproduction_C_inequality_retreat_auto_forward_v4_gpu.ipynb', 'reproduction_C_inequality_retreat_auto_forward_v4_runaway_gpu.ipynb'),
}
INTRO = '''# {title}｜掴んだまま走り去る

`{source}` を元にした系列です（生成元 `paper_reproduction_runaway_bc/build.py`）。
- 成功：物体を保持したまま、車体が掴んだ地点から `RUNAWAY_DISTANCE`（1.5 m）以上離れ、車体と把持台の間が `RUNAWAY_CLEARANCE`（0.2 m）以上あいたとき。Cの退避と同じ形で、距離はCの0.75 mの2倍です（A・B・Cで共通）。
{extra}
上記以外（接近・把持の報酬、罰、観測・行動・PPO・物理）は元と同じです。
'''
SETTINGS = ("\n# Grasp and drive away: success distance and table clearance of the base (m).\n"
            "RUNAWAY_DISTANCE = 1.5\nRUNAWAY_CLEARANCE = 0.2\n")


def patch_once(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError((old[:90], text.count(old)))
    return text.replace(old, new)


def replace_in_functions(text, names, old, new, required=False):
    for name in names:
        start = text.index(f'def {name}(')
        match = re.search(r'\n(?=\S)', text[start + 1:])
        end = start + 1 + match.start() + 1 if match else len(text)
        body = text[start:end]
        if old not in body:
            if required:
                raise ValueError((name, old))
            continue
        text = text[:start] + body.replace(old, new) + text[end:]
    return text


def build(task):
    source, target = TARGETS[task]
    nb = json.loads((ROOT / source).read_text())
    cells = nb['cells']
    get = lambda i: ''.join(cells[i]['source'])

    def put(i, text):
        if cells[i]['cell_type'] == 'code':
            compile(text, f'cell {i}', 'exec')
            cells[i].update(execution_count=None, outputs=[])
        cells[i]['source'] = text.splitlines(keepends=True)

    def patch(i, old, new, count=1):
        put(i, patch_once(get(i), old, new, count))

    legacy = "LEGACY_MODE = TASK_MODE.removesuffix('_RUNAWAY')  # fixtures of the old rules\n"
    if task == 'B':
        put(0, INTRO.format(title='B-I-Auto-v6-Runaway — FastGrasp', source=source, extra=(
            '- 元の成功（2 s保持し、物体がガイドから0.15 m以上）は置き換えました。\n'
            '- 加えた項：Φ=`RUNAWAY_PROGRESS`×[保持中]×min(離れた距離, 1.5)/1.5（既定10）のポテンシャル差（2つ目のシェーピング成分）。物体を落とすと戻ります。\n'
            '- 成功ボーナス `RUNAWAY_SUCCESS_BONUS`（既定20、Aのsuccess_bonusと同じ。元のBにはありません）を5つ目の成分（v6では0）に入れます。\n'
            '- 保持のポテンシャル（v6）などBの他の報酬は残します。Bは15 s、1 m/s、前進のみです。\n')))
        patch(1, "TASK_MODE = 'B_I_AUTO_V6'\n", "TASK_MODE = 'B_I_AUTO_V6_RUNAWAY'\n" + SETTINGS +
              "RUNAWAY_PROGRESS = 10.0       # weight of the driven-away distance potential\n"
              "RUNAWAY_SUCCESS_BONUS = 20.0  # paid at success\n" + legacy)
        patch(4, "        task_mode=mode\n        version6=",
              "        task_mode=mode\n"
              "        self.task_runaway=mode.endswith('_RUNAWAY')\n"
              "        mode=mode.removesuffix('_RUNAWAY')\n"
              "        if self.task_runaway:\n"
              "            self.runaway_distance=float(globals().get('RUNAWAY_DISTANCE',1.5))\n"
              "            self.runaway_clearance=float(globals().get('RUNAWAY_CLEARANCE',.2))\n"
              "            self.runaway_progress=float(globals().get('RUNAWAY_PROGRESS',10.))\n"
              "            self.runaway_bonus=float(globals().get('RUNAWAY_SUCCESS_BONUS',20.))\n"
              "            values=(self.runaway_distance,self.runaway_clearance,self.runaway_progress,self.runaway_bonus)\n"
              "            if not (all(math.isfinite(v) for v in values) and self.runaway_distance>0 and min(values[1:])>=0):\n"
              "                raise ValueError('RUNAWAY_DISTANCE must be > 0; clearance, progress and bonus >= 0')\n"
              "        version6=")
        patch(4, "                grip=grip+w['hold']*self.hold.clamp_max(2.)+w['held']*self.grasped.to(grip.dtype)\n",
              "                grip=grip+w['hold']*self.hold.clamp_max(2.)+w['held']*self.grasped.to(grip.dtype)\n"
              "            if getattr(self,'task_runaway',False):\n"
              "                # Drive away: base distance from the grasp position, capped at the success distance.\n"
              "                away=(base[:,:2]-self.grasp_base[:,:2]).norm(dim=-1).clamp_max(self.runaway_distance)\n"
              "                grip=grip+torch.where(self.grasped,self.runaway_progress*away/self.runaway_distance,0.)\n")
        patch(4, "            success=held&(self.hold>=2.)&((self.object_pose[:,:2]-self.guide[:,:2]).norm(dim=-1)>.15)\n",
              "            success=held&(self.hold>=2.)&((self.object_pose[:,:2]-self.guide[:,:2]).norm(dim=-1)>.15)\n"
              "            runaway=getattr(self,'task_runaway',False)\n"
              "            if runaway:\n"
              "                # Grasp and drive away (the C retreat rule, longer distance).\n"
              "                away=(base[:,:2]-self.grasp_base[:,:2]).norm(dim=-1)\n"
              "                success=held&(away>=self.runaway_distance)&(self.clearance()>=self.runaway_clearance)\n")
        patch(4, "                   +(torch.zeros_like(gd) if getattr(self,'auto_v6',False) else w['hold']*self.hold+w['held']*held),\n",
              "                   +(torch.zeros_like(gd) if getattr(self,'auto_v6',False) else w['hold']*self.hold+w['held']*held)\n"
              "                   +(self.runaway_bonus*success if runaway else 0.),\n")
        text = replace_in_functions(get(7), ('validate_auto_v2', 'validate_auto_v3', 'validate_auto_v4', 'validate_auto_v5', 'validate_auto_v6'),
                                    'TASK_MODE', 'LEGACY_MODE')
        # validate_ab: smoke/checkpoint in the new mode; its hold-success task fixture is a legacy rule.
        text = patch_once(text, "    fixture=make_batch(1,device,TASK_MODE,SEED)\n", "    fixture=make_batch(1,device,LEGACY_MODE,SEED)\n")
        put(7, text + '\n\n' + (HERE / 'validate_runaway_b.py').read_text())
        patch(8, "    report['auto_v6']=validate_auto_v6(DEVICE)\n",
              "    report['auto_v6']=validate_auto_v6(DEVICE)\n    report['runaway']=validate_runaway(DEVICE)\n")
    else:
        put(0, INTRO.format(title='C-IR-Auto-Forward-v4-Runaway', source=source, extra=(
            '- 元のCの退避報酬（Φ=min(離れた距離/1.5, 台との間/0.2) の重み5のポテンシャル差）と成功ボーナス10は、そのまま残します。距離だけが0.75 mから1.5 mに変わります。\n'
            '- 1ステップごとの距離罰の重み STEP_DISTANCE_WEIGHT は 0.3 です（学習済みの比較対象と同じ）。\n')))
        patch(1, "TASK_MODE = 'C_IR_AUTO_FORWARD_V4'\n", "TASK_MODE = 'C_IR_AUTO_FORWARD_V4_RUNAWAY'\n")
        patch(1, "STEP_DISTANCE_WEIGHT = 0.03", "STEP_DISTANCE_WEIGHT = 0.3   # as the trained v4 comparison (v4 default 0.03)" + SETTINGS + legacy)
        patch(4, "        if mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2','C_IR_AUTO_FORWARD_V3',\n",
              "        base_mode=mode.removesuffix('_RUNAWAY')\n"
              "        if base_mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2','C_IR_AUTO_FORWARD_V3',\n")
        patch(4, "        self.auto_v2=mode.endswith(('_V2','_V3','_V4'))\n"
                 "        self.auto_v3=mode.endswith(('_V3','_V4'))\n"
                 "        self.auto_v4=mode.endswith('_V4')\n",
              "        self.auto_v2=base_mode.endswith(('_V2','_V3','_V4'))\n"
              "        self.auto_v3=base_mode.endswith(('_V3','_V4'))\n"
              "        self.auto_v4=base_mode.endswith('_V4')\n")
        patch(4, "        self.retreat=RetreatConfig()\n",
              "        self.task_runaway=mode.endswith('_RUNAWAY')\n"
              "        # Drive away: the retreat distance (and clearance) from the settings; RetreatConfig checks them.\n"
              "        self.retreat=(RetreatConfig(distance=float(globals().get('RUNAWAY_DISTANCE',1.5)),\n"
              "                                    clearance=float(globals().get('RUNAWAY_CLEARANCE',.2)))\n"
              "                      if self.task_runaway else RetreatConfig())\n")
        text = get(7)
        text = replace_in_functions(text, ('validate', 'validate_forward', 'validate_auto_v2', 'validate_auto_v3', 'validate_auto_v4'),
                                    'TASK_MODE', 'LEGACY_MODE')
        # Event fixture lane 3 (success): grasp position 0.25 m beyond the success distance (1.0 m at 0.75).
        text = patch_once(text, "    env.grasp_base[3,0]+=1.\n", "    env.grasp_base[3,0]+=env.retreat.distance+.25\n")
        text = patch_once(text, "def validate_auto_v4(device):\n", "def _validate_auto_v4(device):\n")
        text += '''

def validate_auto_v4(device):
    """The v4 fixtures at the v4 default weight 0.03 (this Notebook trains at 0.3)."""
    previous=globals().get('STEP_DISTANCE_WEIGHT')
    globals()['STEP_DISTANCE_WEIGHT']=.03
    try:
        return _validate_auto_v4(device)
    finally:
        if previous is None: globals().pop('STEP_DISTANCE_WEIGHT')
        else: globals()['STEP_DISTANCE_WEIGHT']=previous
'''
        put(7, text + '\n\n' + (HERE / 'validate_runaway_c.py').read_text())
        patch(8, "auto_v4=validate_auto_v4(DEVICE))", "auto_v4=validate_auto_v4(DEVICE),runaway=validate_runaway(DEVICE))")
        patch(8, "auto_v4=validate_auto_v4('cpu'))", "auto_v4=validate_auto_v4('cpu'),runaway=validate_runaway('cpu'))")
        patch(8, "Path('forward_auto_v4_validation')", "Path('forward_runaway_validation')")
        patch(8, "_v4_{datetime.now()", "_runaway_{datetime.now()")
    (ROOT / target).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return ROOT / target


if __name__ == '__main__':
    for task in sys.argv[1:] or TARGETS:
        print(build(task))

"""Second drive-away variants: B-I-Auto-v6-Runaway2 and C-IR-Auto-Forward-v5-Runaway (sources unchanged).

Results of the first drive-away runs (2026-12-19, seed 42, 3M transitions; knowledge/tasks/
paper_reproduction_retreat.md): B grasped but never drove away; C rarely grasped.
 - B (from the B-I-Auto-v6-Runaway Notebook, B_I_AUTO_V6_RUNAWAY2): after the grasp the approach
   terms kept paying as if the robot still had to reach the pre-grasp point: the per-step heading
   penalty toward it (it turned the base back into the table: all 18 grasps at 1.5M transitions
   ended in a body collision while turning) and the potential of the gripper-to-guide distance
   (-3/m away). In the new mode, once held: the heading penalty is 0, the first shaping component
   (approach potential) does not change after the grasp step, and the gripper potential uses its
   near-guide form (constant while the fingers hold the object). The grasp step itself is paid as
   before. Success, bonus 20, distance potential 10, penalties, observations, actions and PPO are
   those of B_I_AUTO_V6_RUNAWAY.
 - C (from C-IR-Auto-Forward-v5, C_IR_AUTO_FORWARD_V5_RUNAWAY): the drive-away rule of
   paper_reproduction_runaway_bc (retreat distance 1.5 m, clearance 0.2 m, retreat potential and
   bonus unchanged) on top of v5, whose approach potential penalises the lateral misalignment that
   caused the finger penetrations of v4. C has no approach term after the grasp, so the B change
   does not apply.
Fixtures of the old rules run in their own modes; smoke, checkpoint, graph and statistics checks run
in the new mode.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGETS = {
    'B': ('reproduction_B_fastgrasp_inequality_auto_v6_runaway_fast_gpu.ipynb', 'reproduction_B_fastgrasp_inequality_auto_v6_runaway2_fast_gpu.ipynb'),
    'C': ('reproduction_C_inequality_retreat_auto_forward_v5_gpu.ipynb', 'reproduction_C_inequality_retreat_auto_forward_v5_runaway_gpu.ipynb'),
}


def patch_once(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError((old[:90], text.count(old)))
    return text.replace(old, new)


def replace_in_functions(text, names, old, new):
    for name in names:
        start = text.index(f'def {name}(')
        match = re.search(r'\n(?=\S)', text[start + 1:])
        end = start + 1 + match.start() + 1 if match else len(text)
        text = text[:start] + text[start:end].replace(old, new) + text[end:]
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

    if task == 'B':
        put(0, f'''# B-I-Auto-v6-Runaway2 — FastGrasp｜掴んだまま走り去る（把持後は接近の項を止める）

`{source}`（B_I_AUTO_V6_RUNAWAY）を元にした版です（生成元 `paper_reproduction_runaway_v2/build.py`）。

走り去る版の最初の学習では、Bは掴んだあと走り去りませんでした。把持後も接近用の項が残っていたためです。
- 把持前の地点へ向かせる毎ステップの向き罰が残り、掴んだあと車体を台の方へ回して衝突していました（150万遷移で把持18件すべて）。
- 手先とガイドの距離のポテンシャル（離れるほど下がる）も残り、走り去るほど報酬が減っていました。

この版では、保持している間は次のようにします。
- 向き罰は0にします。
- 1つ目のシェーピング成分（接近のポテンシャル）は、把持したステップより後は変わりません。把持したステップの分は元どおり払います。
- グリッパのポテンシャルは、ガイド近くの形（指が物体を保持している間は一定）を使います。

成功（保持し、掴んだ地点から1.5 m以上、台との間0.2 m以上）、成功ボーナス20、離れた距離のポテンシャル10、罰、観測・行動・PPO・物理は B_I_AUTO_V6_RUNAWAY と同じです。
''')
        patch(1, "TASK_MODE = 'B_I_AUTO_V6_RUNAWAY'\n", "TASK_MODE = 'B_I_AUTO_V6_RUNAWAY2'\n")
        patch(1, "LEGACY_MODE = TASK_MODE.removesuffix('_RUNAWAY')  # fixtures of the old rules\n",
              "LEGACY_MODE = 'B_I_AUTO_V6'  # fixtures of the old rules\n"
              "RUNAWAY1_MODE = 'B_I_AUTO_V6_RUNAWAY'  # the first drive-away rules (comparison fixtures)\n")
        patch(4, "        self.task_runaway=mode.endswith('_RUNAWAY')\n        mode=mode.removesuffix('_RUNAWAY')\n",
              "        self.task_runaway=mode.endswith(('_RUNAWAY','_RUNAWAY2'))\n"
              "        # Runaway2: the approach terms stop once the object is held.\n"
              "        self.runaway_freeze=mode.endswith('_RUNAWAY2')\n"
              "        mode=mode.removesuffix('_RUNAWAY2').removesuffix('_RUNAWAY')\n")
        patch(4, "        grip=torch.where(gd>.2,w['gripper_far']/(1+2*hand.abs()),w['gripper_near']/(1+2*(hand-target).abs()))\n        if getattr(self,'auto_v3',False):\n",
              "        far=gd>.2\n"
              "        if getattr(self,'runaway_freeze',False):\n"
              "            far=far&~self.grasped  # held: the near-guide form, constant while the fingers hold the object\n"
              "        grip=torch.where(far,w['gripper_far']/(1+2*hand.abs()),w['gripper_near']/(1+2*(hand-target).abs()))\n"
              "        if getattr(self,'auto_v3',False):\n")
        patch(4, "                terms=(shaped[:,0],terms[1],terms[2],shaped[:,1],*terms[4:])\n",
              "                terms=(shaped[:,0],terms[1],terms[2],shaped[:,1],*terms[4:])\n"
              "            if getattr(self,'runaway_freeze',False):\n"
              "                # Runaway2: after the grasp step the approach potential no longer changes,\n"
              "                # and the heading penalty toward the pre-grasp point is 0 while held.\n"
              "                carried=held&was_phase\n"
              "                terms=(torch.where(carried,0.,terms[0]),torch.where(held,0.,terms[1]),*terms[2:])\n")
        text = get(7)
        # The first drive-away fixture checks its own rules in its own mode.
        text = patch_once(text, "def validate_runaway(device):\n    env=make_batch(1,device,TASK_MODE,SEED)\n",
                          "def validate_runaway(device, mode=None):\n    mode=mode or RUNAWAY1_MODE\n    env=make_batch(1,device,mode,SEED)\n")
        text = replace_in_functions(text, ('validate_runaway',), 'judge(TASK_MODE', 'judge(mode')
        text = replace_in_functions(text, ('validate_runaway',), 'state(TASK_MODE', 'state(mode')
        text = replace_in_functions(text, ('validate_runaway',), 'make_batch(1,device,TASK_MODE,SEED)', 'make_batch(1,device,mode,SEED)')
        text = replace_in_functions(text, ('validate_runaway',), 'mode=TASK_MODE,', 'mode=mode,')
        put(7, text + '\n\n' + (HERE / 'validate_runaway2_b.py').read_text())
        patch(8, "    report['runaway']=validate_runaway(DEVICE)\n",
              "    report['runaway']=validate_runaway(DEVICE)\n    report['runaway2']=validate_runaway2(DEVICE)\n")
    else:
        put(0, f'''# C-IR-Auto-Forward-v5-Runaway｜掴んだまま走り去る

`{source}`（C_IR_AUTO_FORWARD_V5）を元にした版です（生成元 `paper_reproduction_runaway_v2/build.py`）。
- 成功：物体を保持したまま、車体が掴んだ地点から `RUNAWAY_DISTANCE`（1.5 m）以上離れ、車体と把持台の間が `RUNAWAY_CLEARANCE`（0.2 m）以上あいたとき（A・B・Cで共通）。
- 退避の報酬（Φ=min(離れた距離/1.5, 台との間/0.2) の重み5のポテンシャル差）と成功ボーナス10は元のまま。距離だけが0.75 mから1.5 mに変わります。
- 接近はv5（横ずれ・向きずれのポテンシャル、ALIGN_WEIGHT 1.0、ALIGN_RADIUS 0.3 m、STEP_DISTANCE_WEIGHT 0.3）です。走り去る版の最初のC（v4から）は把持が少なく、止まる方策に収束しました。

上記以外（観測・行動・PPO・物理）は元と同じです。
''')
        patch(1, "TASK_MODE = 'C_IR_AUTO_FORWARD_V5'\n", "TASK_MODE = 'C_IR_AUTO_FORWARD_V5_RUNAWAY'\n")
        patch(1, "STEP_DISTANCE_WEIGHT = 0.3   # v5 compares against v4 at 0.3 (v4 default 0.03)",
              "STEP_DISTANCE_WEIGHT = 0.3   # v5 compares against v4 at 0.3 (v4 default 0.03)"
              "\n# Grasp and drive away: success distance and table clearance of the base (m).\n"
              "RUNAWAY_DISTANCE = 1.5\nRUNAWAY_CLEARANCE = 0.2\n"
              "LEGACY_MODE = TASK_MODE.removesuffix('_RUNAWAY')  # fixtures of the old rules\n")
        patch(4, "        if mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2','C_IR_AUTO_FORWARD_V3',\n",
              "        base_mode=mode.removesuffix('_RUNAWAY')\n"
              "        if base_mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2','C_IR_AUTO_FORWARD_V3',\n")
        patch(4, "        self.auto_v2=mode.endswith(('_V2','_V3','_V4','_V5'))\n"
                 "        self.auto_v3=mode.endswith(('_V3','_V4','_V5'))\n"
                 "        self.auto_v4=mode.endswith(('_V4','_V5'))\n"
                 "        self.auto_v5=mode.endswith('_V5')\n",
              "        self.auto_v2=base_mode.endswith(('_V2','_V3','_V4','_V5'))\n"
              "        self.auto_v3=base_mode.endswith(('_V3','_V4','_V5'))\n"
              "        self.auto_v4=base_mode.endswith(('_V4','_V5'))\n"
              "        self.auto_v5=base_mode.endswith('_V5')\n")
        patch(4, "        self.retreat=RetreatConfig()\n",
              "        self.task_runaway=mode.endswith('_RUNAWAY')\n"
              "        # Drive away: the retreat distance (and clearance) from the settings; RetreatConfig checks them.\n"
              "        self.retreat=(RetreatConfig(distance=float(globals().get('RUNAWAY_DISTANCE',1.5)),\n"
              "                                    clearance=float(globals().get('RUNAWAY_CLEARANCE',.2)))\n"
              "                      if self.task_runaway else RetreatConfig())\n")
        text = get(7)
        text = replace_in_functions(text, ('validate', 'validate_forward', 'validate_auto_v2'), 'TASK_MODE', 'LEGACY_MODE')
        text = patch_once(text, "    env.grasp_base[3,0]+=1.\n", "    env.grasp_base[3,0]+=env.retreat.distance+.25\n")
        put(7, text + '\n\n' + (ROOT / 'paper_reproduction_runaway_bc' / 'validate_runaway_c.py').read_text())
        patch(8, "auto_v5=validate_auto_v5(DEVICE))", "auto_v5=validate_auto_v5(DEVICE),runaway=validate_runaway(DEVICE))", count=get(8).count("auto_v5=validate_auto_v5(DEVICE))"))
        patch(8, "auto_v5=validate_auto_v5('cpu')", "auto_v5=validate_auto_v5('cpu'),runaway=validate_runaway('cpu')")
        patch(8, "Path('forward_auto_v5_validation')", "Path('forward_v5_runaway_validation')")
        patch(8, "_v5_{datetime.now()", "_v5_runaway_{datetime.now()")
    (ROOT / target).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return ROOT / target


if __name__ == '__main__':
    for task in sys.argv[1:] or TARGETS:
        print(build(task))

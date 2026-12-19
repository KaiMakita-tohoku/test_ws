"""Generate A "grasp and drive away" variants (A_I_AUTO_V5_RUNAWAY, A_I_AUTO_V5_RUNAWAY_PUSH); sources unchanged.

User instruction 2026-12-19: A's task is to grasp the object and drive away with it ("取ったまま走り去る").
Answers: the C retreat rule with a larger distance (also to be used for the other tasks from now on),
reward = before/after difference of the distance driven away, transport terms and the release
retreat removed, applied to both A-v5 and A-v5-push. In the automatic-gripper A modes the object
is never released, so the original success (release on the destination, then retreat) was unreachable.
 - Success: held, base >= RUNAWAY_DISTANCE (1.5 m, C uses 0.75) from where it was at the grasp
   (grasp_base), and base-to-pickup-table clearance >= RUNAWAY_CLEARANCE (0.2 m, as C).
   success_bonus (20) is paid; the episode ends as success.
 - Removed: transport terms (heading, object/goal proximity, the v5 carry potential),
   support_bonus, release_bonus, retreat_progress.
 - Added: the potential Phi=RUNAWAY_PROGRESS*[held]*min(d, D)/D, d = base distance from grasp_base
   (default 10), in the second shaping component; dropping the object takes it back.
Approach, detection and grasp terms, penalties, observations, actions, PPO and physics unchanged.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGETS = {
    'base': ('reproduction_A_jung_inequality_auto_v5_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v5_runaway_fast_gpu.ipynb',
             "TASK_MODE = 'A_I_AUTO_V5'\n", "TASK_MODE = 'A_I_AUTO_V5_RUNAWAY'\n"),
    'push': ('reproduction_A_jung_inequality_auto_v5_push_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v5_runaway_push_fast_gpu.ipynb',
             "TASK_MODE = 'A_I_AUTO_V5_PUSH'\n", "TASK_MODE = 'A_I_AUTO_V5_RUNAWAY_PUSH'\n"),
}
INTRO = '''# {title}｜A：掴んだまま走り去る

`{source}` を元にした系列です（生成元 `paper_reproduction_a_runaway/build.py`）。元との違いはAのタスクの終わり方と報酬です。
- 成功：物体を保持したまま、車体が掴んだ地点から `RUNAWAY_DISTANCE`（1.5 m）以上離れ、車体と把持台の間が `RUNAWAY_CLEARANCE`（0.2 m）以上あいたとき。Cの退避と同じ形で、距離はCの0.75 mの2倍です。成功ボーナス20を与えて話を終えます。
- 外した項：搬送の項（置き場所への向き・物体と置き場所の近さ・置き場所の近さ、v5の搬送ポテンシャル）、支持ボーナス、解放ボーナス、退避の項。
- 加えた項：Φ=`RUNAWAY_PROGRESS`×[保持中]×min(離れた距離, 1.5)/1.5（既定10）のポテンシャル差。2つ目のシェーピング成分に入ります。物体を落とすと戻ります。
- 自動閉鎖のAでは物体を離さないため、元の成功（置き場所で離して退避）には到達できませんでした。

接近・検出・把持の報酬、罰、観測・行動・PPO・物理は元と同じです。
'''
LEGACY = "LEGACY_MODE = TASK_MODE.replace('_RUNAWAY','').removesuffix('_PUSH')  # fixtures of the v2-v5 rules\n"


def patch_once(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError((old[:90], text.count(old)))
    return text.replace(old, new)


def replace_in_functions(text, names, old, new):
    for name in names:
        start = text.index(f'\ndef {name}(') + 1
        match = re.search(r'\n(?=\S)', text[start + 1:])
        end = start + 1 + match.start() + 1 if match else len(text)
        body = text[start:end]
        if old not in body:
            raise ValueError((name, old))
        text = text[:start] + body.replace(old, new) + text[end:]
    return text


def build(key):
    source, target, old_mode, new_mode = TARGETS[key]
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

    put(0, INTRO.format(title=new_mode.split("'")[1], source=source))
    patch(1, old_mode, new_mode + "\n# Grasp and drive away: success distance and table clearance of the base (m), potential weight.\nRUNAWAY_DISTANCE = 1.5\nRUNAWAY_CLEARANCE = 0.2\nRUNAWAY_PROGRESS = 10.0\n" + LEGACY)
    patch(4, "        task_mode=mode\n",
          "        task_mode=mode\n"
          "        self.task_runaway=mode.removesuffix('_PUSH').endswith('_RUNAWAY')\n"
          "        mode=mode.replace('_RUNAWAY','')\n"
          "        if self.task_runaway:\n"
          "            self.runaway_distance=float(globals().get('RUNAWAY_DISTANCE',1.5))\n"
          "            self.runaway_clearance=float(globals().get('RUNAWAY_CLEARANCE',.2))\n"
          "            self.runaway_progress=float(globals().get('RUNAWAY_PROGRESS',10.))\n"
          "            if not (self.runaway_distance>0 and self.runaway_clearance>=0 and self.runaway_progress>=0\n"
          "                    and math.isfinite(self.runaway_distance+self.runaway_clearance+self.runaway_progress)):\n"
          "                raise ValueError('RUNAWAY_DISTANCE must be > 0, RUNAWAY_CLEARANCE and RUNAWAY_PROGRESS >= 0')\n")
    patch(4, "                second=second+torch.where((self.stage==2)|(self.stage==3),carry,0.)\n",
          "                if getattr(self,'task_runaway',False):\n"
          "                    # Grasp and drive away: base distance from the grasp position, capped at the success distance.\n"
          "                    away=(self.drive.pose[:,:2]-self.grasp_base[:,:2]).norm(dim=-1).clamp_max(self.runaway_distance)\n"
          "                    second=second+torch.where(self.grasped,self.runaway_progress*away/self.runaway_distance,0.)\n"
          "                else:\n"
          "                    second=second+torch.where((self.stage==2)|(self.stage==3),carry,0.)\n")
    patch(4, "            success=retreat&(d>.25)&((self.arm.q-self.initial_q).norm(dim=-1)<.4)\n",
          "            success=retreat&(d>.25)&((self.arm.q-self.initial_q).norm(dim=-1)<.4)\n"
          "            runaway=getattr(self,'task_runaway',False)\n"
          "            if runaway:\n"
          "                # Grasp and drive away (the C retreat rule, longer distance).\n"
          "                away=(base[:,:2]-self.grasp_base[:,:2]).norm(dim=-1)\n"
          "                success=held&(away>=self.runaway_distance)&(self.clearance()>=self.runaway_clearance)\n")
    patch(4, "                   transport*((0. if getattr(self,'auto_v5',False)",
          "                   (0. if runaway else 1.)*transport*((0. if getattr(self,'auto_v5',False)")
    patch(4, "                   w['retreat_progress']*(retreat*(", "                   (0. if runaway else 1.)*w['retreat_progress']*(retreat*(")
    fixtures = ('validate_auto_v2', 'validate_auto_v3', 'validate_auto_v4', 'validate_auto_v5')
    text = get(7)
    for old in ('TASK_MODE', 'BASE_MODE'):
        try:
            text = replace_in_functions(text, fixtures, old, 'LEGACY_MODE')
        except ValueError:
            pass
    # validate_ab: the smoke/checkpoint part keeps the new mode; its release/retreat task fixture
    # belongs to the legacy rules (validate_runaway tests the new success).
    text = patch_once(text, "    fixture=make_batch(1,device,TASK_MODE,SEED)\n", "    fixture=make_batch(1,device,LEGACY_MODE,SEED)\n")
    put(7, text + '\n\n' + (HERE / 'validate_runaway.py').read_text())
    patch(8, "    report['auto_v5']=validate_auto_v5(DEVICE)\n",
          "    report['auto_v5']=validate_auto_v5(DEVICE)\n    report['runaway']=validate_runaway(DEVICE)\n")
    (ROOT / target).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return ROOT / target


if __name__ == '__main__':
    for key in sys.argv[1:] or TARGETS:
        print(build(key))

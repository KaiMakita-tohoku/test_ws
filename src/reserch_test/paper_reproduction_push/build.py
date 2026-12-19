"""Generate the object-push variants of A-I-Auto-v5 and C-IR-Auto-Forward-v4 (sources kept unchanged).

User instruction 2026-12-19: make the finger-object physics closer to reality, so that a finger
hitting the object moves it, for A and C, with translation and rotation. Failure (unsafe penalty
-10, terminal) only when the object falls off the tabletop or the fingers close without catching
it. The change is the same in both environments (TASK_MODE suffix _PUSH, push_method.py):
 - Before a capture, finger contact pushes the object (quasi-static, frictionless finger contact,
   ellipsoidal limit surface) instead of ending the episode as a finger penetration.
 - The object falls (push_failure) when its centre leaves the tabletop.
 - Grasp missed (push_failure): the fingers close to zero opening without a capture.
 - Capture no longer needs the swept front-entry audit (penetration cannot happen); the object
   must still lie wholly between the fingers.
 - Termination code 2 keeps its slot and unsafe penalty, renamed push_failure; the info fields
   object_dropped, grasp_missed, push_depth and object_shift tell the cases apart.
Base settings: A-I-Auto-v5 as is; C-IR-Auto-Forward-v4 at STEP_DISTANCE_WEIGHT 0.3 (the trained
comparison). Rewards, observations, actions and PPO are unchanged. Fixtures that test the base
rules (finger penetration, v2-v5 reward fixtures) run in the base mode; the backend, graph and
training-smoke checks run in the push mode.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGETS = {
    'A': ('reproduction_A_jung_inequality_auto_v5_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v5_push_fast_gpu.ipynb'),
    'C': ('reproduction_C_inequality_retreat_auto_forward_v4_gpu.ipynb', 'reproduction_C_inequality_retreat_auto_forward_v4_push_gpu.ipynb'),
}
INTRO = '''# {title}｜指と物体の押し（並進＋回転）

`{source}` を元にした押し実験の系列です（生成元 `paper_reproduction_push/build.py`）。元との違いは物体と指の物理だけです。
- 把持の前に指が物体に当たると、物体が押されて動きます（並進と回転）。指の貫通で話が終わることはありません。モデルは準静的な平面押し（指との接触は摩擦なし、台との摩擦は一様圧力の楕円近似）です。
- 物体の中心が台の外に出たら落下として失敗（−10、終了）です。
- 自動閉鎖で指が閉じ切ったのに何も掴めなかったら、掴み損ねとして失敗（−10、終了）です。
- 物体が指の間に完全に入っていれば把持できます（貫通が起きないので、前方からの進入判定は不要にしました）。
- 終了理由の番号2は「push_failure」（落下または掴み損ね）です。内訳は情報 `object_dropped`・`grasp_missed` に記録します。`push_depth`（接触判定の開始時の最大のめり込み）と `object_shift`（物体の初期位置からの移動）も記録します。
{extra}
報酬・観測・行動・PPOは元と同じです。
'''


def patch_once(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError((old[:90], text.count(old)))
    return text.replace(old, new)


def replace_in_functions(text, names, old, new):
    """Replace old by new inside the named top-level functions only."""
    for name in names:
        start = text.index(f'\ndef {name}(') + 1
        match = re.search(r'\n(?=\S)', text[start + 1:])
        end = start + 1 + match.start() + 1 if match else len(text)
        body = text[start:end]
        if old not in body:
            raise ValueError((name, old))
        text = text[:start] + body.replace(old, new) + text[end:]
    return text


def common_env(text):
    method = (HERE / 'push_method.py').read_text()
    text = patch_once(text, "    def step(self,action,*,record_fault=False):\n",
                      method + "    def step(self,action,*,record_fault=False):\n")
    text = patch_once(text, "        for k in range(math.ceil(c.dt/c.arm_dt)):\n",
                      "        push_dropped=torch.zeros_like(self.grasped)\n"
                      "        push_missed=torch.zeros_like(self.grasped)\n"
                      "        push_depth=torch.zeros_like(self.opening)\n"
                      "        for k in range(math.ceil(c.dt/c.arm_dt)):\n")
    text = patch_once(text,
        "            was_entered=self.entry\n"
        "            self.entry,self.departing,penetration,overflow=self.sweep.audit(old,old_relative_yaw,\n"
        "                relative,relative_yaw,self.opening,self.entry,self.departing,can_pinch)\n",
        "            was_entered=self.entry\n"
        "            if self.object_push:\n"
        "                # Push: finger contact moves the object (push_method.py) before the audit.\n"
        "                relative,relative_yaw,dropped,depth=self.push_object(old,old_relative_yaw,relative,\n"
        "                    relative_yaw,ee,yaw,can_pinch)\n"
        "                push_depth=torch.maximum(push_depth,depth)\n"
        "                push_dropped|=dropped\n"
        "            self.entry,self.departing,penetration,overflow=self.sweep.audit(old,old_relative_yaw,\n"
        "                relative,relative_yaw,self.opening,self.entry,self.departing,can_pinch)\n"
        "            if self.object_push:\n"
        "                # No finger penetration with push; code 2 is the object falling (or a miss below).\n"
        "                penetration=dropped\n")
    text = patch_once(text, "            valid=self.entry&fits&(width<=c.opening)\n",
                      "            valid=(self.entry|self.object_push)&fits&(width<=c.opening)\n")
    text = patch_once(text,
        "            new=can_pinch&~penetration&~overflow&~outside&closing&valid&(self.opening<=width+1e-8)\n",
        "            new=can_pinch&~penetration&~overflow&~outside&closing&valid&(self.opening<=width+1e-8)\n"
        "            if self.object_push:\n"
        "                missed=self.push_grasp_missed(can_pinch,overflow,outside,closing,new)\n"
        "                push_missed|=missed\n"
        "                penetration=penetration|missed\n")
    text = patch_once(text, "        if record_fault:\n            extras['before_reset']=capture(self)\n",
                      "        if self.object_push:\n"
                      "            extras.update(object_dropped=push_dropped,grasp_missed=push_missed,push_depth=push_depth,\n"
                      "                          object_shift=(self.object_pose[:,:2]-self.initial_object[:2]).norm(dim=-1))\n"
                      "        if record_fault:\n            extras['before_reset']=capture(self)\n")
    return text


REASON_RENAME = ("        if self.object_push:\n"
                 "            self.REASONS=(*type(self).REASONS[:2],'push_failure',*type(self).REASONS[3:])\n")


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

    push_settings = ("\n# Object push (paper_reproduction_push): contact evaluations per arm substep, >= 1.\n"
                     "PUSH_SUBSTEPS = 32\n"
                     "BASE_MODE = TASK_MODE.removesuffix('_PUSH')  # fixtures of the unpushed rules\n")
    env = common_env(get(4))
    if task == 'C':
        put(0, INTRO.format(title='C-IR-Auto-Forward-v4-Push', source=source,
                            extra='- 1ステップごとの距離罰の重み STEP_DISTANCE_WEIGHT は 0.3 です（学習済みの比較対象と同じ）。\n'))
        patch(1, "TASK_MODE = 'C_IR_AUTO_FORWARD_V4'\n", "TASK_MODE = 'C_IR_AUTO_FORWARD_V4_PUSH'\n")
        patch(1, "STEP_DISTANCE_WEIGHT = 0.03", "STEP_DISTANCE_WEIGHT = 0.3   # push comparison against v4 at 0.3 (v4 default 0.03)" + push_settings)
        env = patch_once(env, "        if mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2','C_IR_AUTO_FORWARD_V3',\n",
                         "        base_mode=mode.removesuffix('_PUSH')\n"
                         "        if base_mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2','C_IR_AUTO_FORWARD_V3',\n")
        env = patch_once(env, "        self.auto_v2=mode.endswith(('_V2','_V3','_V4'))\n"
                              "        self.auto_v3=mode.endswith(('_V3','_V4'))\n"
                              "        self.auto_v4=mode.endswith('_V4')\n",
                         "        self.auto_v2=base_mode.endswith(('_V2','_V3','_V4'))\n"
                         "        self.auto_v3=base_mode.endswith(('_V3','_V4'))\n"
                         "        self.auto_v4=base_mode.endswith('_V4')\n")
        env = patch_once(env, "        self.sweep=FingerSweep(z,config)\n",
                         "        self.sweep=FingerSweep(z,config)\n"
                         "        self.object_push=mode.endswith('_PUSH')\n"
                         "        self.init_push()\n" + REASON_RENAME)
        put(4, env)
        text = replace_in_functions(get(7), ('validate', 'validate_forward', 'validate_auto_v2'), 'TASK_MODE', 'BASE_MODE')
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
        put(7, text + '\n\n' + (HERE / 'validate_push.py').read_text())
        patch(8, "auto_v4=validate_auto_v4(DEVICE))", "auto_v4=validate_auto_v4(DEVICE),push=validate_push(DEVICE))")
        patch(8, "auto_v4=validate_auto_v4('cpu'))", "auto_v4=validate_auto_v4('cpu'),push=validate_push('cpu'))")
        patch(8, "Path('forward_auto_v4_validation')", "Path('forward_push_validation')")
        patch(8, "_v4_{datetime.now()", "_push_{datetime.now()")
    else:
        put(0, INTRO.format(title='A-I-Auto-v5-Push — jung', source=source, extra=''))
        patch(1, "TASK_MODE = 'A_I_AUTO_V5'\n", "TASK_MODE = 'A_I_AUTO_V5_PUSH'\n" + push_settings)
        env = patch_once(env, "        task_mode=mode\n", "        task_mode=mode\n        mode=mode.removesuffix('_PUSH')\n")
        env = patch_once(env, "        self.sweep=FingerSweep(z,config)\n",
                         "        self.sweep=FingerSweep(z,config)\n        self.object_push=False\n        self.init_push()\n")
        env = patch_once(env, "        self.mode=task_mode\n",
                         "        self.mode=task_mode\n        self.object_push=task_mode.endswith('_PUSH')\n" + REASON_RENAME)
        put(4, env)
        text = replace_in_functions(get(7), ('validate_auto_v2', 'validate_auto_v3', 'validate_auto_v4', 'validate_auto_v5'),
                                    'TASK_MODE', 'BASE_MODE')
        put(7, text + '\n\n' + (HERE / 'validate_push.py').read_text())
        patch(8, "    report['auto_v5']=validate_auto_v5(DEVICE)\n",
              "    report['auto_v5']=validate_auto_v5(DEVICE)\n    report['push']=validate_push(DEVICE)\n")
        patch(10, "('body_collision','finger_penetration','out_of_bounds')", "('body_collision','finger_penetration','push_failure','out_of_bounds')")
    (ROOT / target).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return ROOT / target


if __name__ == '__main__':
    for task in sys.argv[1:] or TARGETS:
        print(build(task))

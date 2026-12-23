"""Goal-region variants with a front LiDAR: A (push), B and C (sources unchanged).

Probe of the drive-away runs (2026-12-20, knowledge/tasks/paper_reproduction_retreat.md): from every B grasp
state some fixed base command drove 1.5 m away, but which one worked differed from state to state; the
policies stopped (B) or collided (C). The B/C observations carry no table geometry. User decisions
(2026-12-20): add a LiDAR (16 rays over the front 180 deg, 2 m, tables only, no walls), and replace
"drive 1.5 m away in any direction" by a fixed goal region: success when the object is held, the base centre
is inside the circle GOAL_CENTER (0.15, -2.0) / GOAL_RADIUS 0.4 m and the base-table clearance is at least
RUNAWAY_CLEARANCE (0.2 m). Reverse driving stays disallowed in B and C.

Mode suffix _GOAL on the drive-away mode of each source:
 - A: A_I_AUTO_V5_RUNAWAY_PUSH_GOAL, B: B_I_AUTO_V6_RUNAWAY2_GOAL, C: C_IR_AUTO_FORWARD_V5_RUNAWAY_GOAL.
 - Observation: the source observation, then LIDAR_BEAMS distances / LIDAR_RANGE and the region centre in
   the base frame (+18 entries).
 - Reward: the drive-away distance term min(d, 1.5)/1.5 becomes the progress toward the region,
   1 - gap(base)/gap(grasp position) clamped to [-1, 1] (gap: distance to the region boundary, 0 inside).
   A/B: weight RUNAWAY_PROGRESS (10) in the shaping potential; C: Phi=min(progress in [0,1], clearance/0.2)
   with the retreat weight 5, gamma 0.99. Success bonuses unchanged (A success_bonus, B 20, C 10).
 - Everything else (approach, grasp, push, physics, actions, PPO) is that of the source mode.
No per-lane state is added: the progress uses the stored grasp position and the LiDAR the current pose.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGETS = {
    'A': ('reproduction_A_jung_inequality_auto_v5_runaway_push_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v5_goal_push_fast_gpu.ipynb'),
    'B': ('reproduction_B_fastgrasp_inequality_auto_v6_runaway2_fast_gpu.ipynb', 'reproduction_B_fastgrasp_inequality_auto_v6_goal_fast_gpu.ipynb'),
    'C': ('reproduction_C_inequality_retreat_auto_forward_v5_runaway_gpu.ipynb', 'reproduction_C_inequality_retreat_auto_forward_v5_goal_gpu.ipynb'),
    # A goal version with forward-only driving (user request 2026-12-20, "Aも前進のみの拘束をいれて").
    'AF': ('reproduction_A_jung_inequality_auto_v5_runaway_push_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v5_goal_push_forward_fast_gpu.ipynb'),
    # ... plus a stop penalty before the grasp (user request 2026-12-21, "作り始めて"; nostop_method.py).
    'AFS': ('reproduction_A_jung_inequality_auto_v5_runaway_push_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v5_goal_push_forward_nostop_fast_gpu.ipynb'),
    # ... forward-only with a random layout per episode (user request 2026-12-21, "初期位置や机の位置をランダム化して";
    # layout_method.py).
    'AFL': ('reproduction_A_jung_inequality_auto_v5_runaway_push_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v5_goal_push_forward_layout_fast_gpu.ipynb'),
    # ... random layout with a smooth forward command (tanh(a0)+1)/2 of the raw action (user approval 2026-12-22,
    # "進めて"; the layout run's policy held a0 near -2.75 while carrying, so the clamp at -1 stopped it).
    'AFLT': ('reproduction_A_jung_inequality_auto_v5_runaway_push_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v5_goal_push_forward_layout_tanh_fast_gpu.ipynb'),
    # ... plus start and goal at least 0.5 m from the tables (user decisions 2026-12-22, "2で0.5mにして",
    # "行き先も0.5mで"; start_clearance_method.py).
    'AFLTC': ('reproduction_A_jung_inequality_auto_v5_runaway_push_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v5_goal_push_forward_layout_tanh_clear_fast_gpu.ipynb'),
}
CLEAR_NOTE = '''
## 初期位置と行先を机から離す（`A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_LAYOUT_TANH_CLEAR`）

滑らかな前進指令の版で、次の3点だけを変えた版です。
- 初期位置：台車の外形がどの台からも `LAYOUT_START_CLEARANCE`（0.5 m）以上離れた候補だけを使います（元の32候補に、机・物体・行先を決めたあとで同じ分布の候補を224個足し、元の条件とこの条件を両方満たす最初のもの）。候補は世界座標の決まった1 m四方から引くため、机がそちらへ寄った配置では0.5 m離れた場所が少なく（最悪の隅で4.6%）、足す候補が32個だった最初の学習は約4万回に1回どの候補も満たさず3.95 Mで止まりました。256候補では、配置の分布で平均した見つからない確率は約1.2e-10です（10万配置で測定、64候補では3.3e-5で実測の2.6e-5と一致）。滑らかな前進指令の版では、初期配置の1.4%（2048配置での上限）が前進のみでは机に当たらずに離れられず、どれも机から0.18 m未満でした。
- 行先の領域：中心を台と作業範囲の端から（台車の外接半径＋`LAYOUT_GOAL_CLEARANCE`（0.5 m））以上離します（元は＋0.2 m）。台車が行先の中心にいるとき台から0.5 m離れます。成功の条件（台との間0.2 m以上）は元のままです。
- 作業範囲：LiDARで見えない作業範囲の端（外に出ると終了）を各辺 `LAYOUT_WORKSPACE_EXPAND`（3 m）外へ広げます。1 m以上広げると端が行先の候補を外さなくなります。
'''
SETTINGS_CLEAR = '''
# Start and goal clearance (paper_reproduction_goal/start_clearance_method.py): start footprint and goal-centre base
# at least this far from every table (m).
LAYOUT_START_CLEARANCE = 0.5
LAYOUT_GOAL_CLEARANCE = 0.5
# Out-of-bounds edge moved outwards on every side (m).
LAYOUT_WORKSPACE_EXPAND = 3.0
'''
TANH_NOTE = '''
## 滑らかな前進指令（`A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_LAYOUT_TANH`）

配置のランダム化版で、並進指令を `(a0+1)/2` から `(tanh(a0)+1)/2` に変えた版です。a0 は −1〜1 に切り詰める前の値を使います（a0→−∞で停止、0で半分、+∞で最大速度、後退なし）。配置のランダム化版の方策は物体を持っている間 a0 の平均が約 −2.75（標準偏差0.64）で、−1 での切り詰めのため標本化しても99%の確率で速度0になり、前進を試す機会がほぼありませんでした。この変換では a0 のどの値でも速度が連続的に変わり、平らな部分がありません。旋回指令、アーム、把持、報酬（行動の大きさの罰は切り詰めた行動に掛かる）、観測（前回の行動も切り詰めた値）、配置、PPOは配置のランダム化版と同じです。
'''
LAYOUT_NOTE = '''
## 配置のランダム化（`A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_LAYOUT`）

前進のみ版に、エピソードごとの配置のランダム化を加えます（停止への罰はなし）。
- 机：位置を±`LAYOUT_TABLE_SHIFT`（0.5 m）、向きを±`LAYOUT_TABLE_YAW`（30°）の一様分布でずらします。行先の台（transport用のもう1つの台）も一緒に動きます。
- 机上の物体：机の長辺に沿って±`LAYOUT_OBJECT_SHIFT`（0.3 m）ずらします（縁からの距離と向きはそのまま）。
- 初期位置：段階的に広げる仕組みを使わず、最初から最も広い範囲（評価と同じ 1.0：中心 (−1, −1)、±0.5 m、向き±90°）から選びます。
- 行先の領域：机の中心から `LAYOUT_GOAL_DISTANCE`（1.5〜2.5 m）、方向は全周から選びます。中心が台や作業範囲の端に（台車の外接半径＋`RUNAWAY_CLEARANCE`）より近い候補は捨てます。

観測と報酬はすべてロボットから見た相対値なので、台を世界座標で動かす代わりに、台を固定したまま初期位置・物体・行先を逆向きに動かして実装しています（作業範囲の端も台と一緒に動く扱い）。試験で、実際に台を動かした場面と観測・報酬・終了が一致することを確かめています。
'''
SETTINGS_LAYOUT = '''
# Random layout per episode (paper_reproduction_goal/layout_method.py): table shift (m) and turn (rad), object slide
# along the table edge (m), goal-region distance from the table centre (m). The start uses the widest range.
LAYOUT_TABLE_SHIFT = 0.5
LAYOUT_TABLE_YAW = 0.5235987755982988
LAYOUT_OBJECT_SHIFT = 0.3
LAYOUT_GOAL_DISTANCE = (1.5, 2.5)
'''
NOSTOP_NOTE = '''
## 把持前の停止への罰（`A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_NOSTOP`）

前進のみ版に、物体を保持していない間に台車の並進速度の絶対値が `STOP_SPEED`（0.05 m/s、停止時間の統計と同じ閾値）未満のstepごとに `−STOP_PENALTY×dt`（`STOP_PENALTY` 0.2／秒）を加えます。前進のみ版の100話評価では失敗の大半が把持前に止まったままの時間切れで、時間切れの報酬（約+3）が衝突（約−6）より高かったためです。上限：`STOP_PENALTY`×エピソード長（30 s）は衝突の罰 `unsafe_penalty`（10）以下でなければ拒否します（ぶつかって終わる方が止まり続けるより得にならないように）。それ以外は前進のみ版と同じです。
'''
SETTINGS_NOSTOP = '''
# Stop penalty before the grasp (paper_reproduction_goal/nostop_method.py): STOP_PENALTY per second while the
# object is not held and |base linear speed| < STOP_SPEED (m/s). STOP_PENALTY x duration <= unsafe_penalty.
STOP_PENALTY = 0.2
STOP_SPEED = 0.05
'''
FORWARD_NOTE = '''
## 前進のみ（`A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD`）

上の行先版Aに、B・Cと同じ前進のみの拘束を加えた版です。台車の並進指令を `(a0+1)/2`（a0=−1で停止、+1で最大速度、後退なし）にします。B・Cと同じ割り当てです。旋回指令、アーム、把持、報酬（行動の大きさの罰は元どおり生の行動 a に掛かる）、観測、PPOは行先版Aと同じです。
'''
SETTINGS = '''
# Goal region (paper_reproduction_goal): fixed circle in world coordinates (m).
GOAL_CENTER = (0.15, -2.0)
GOAL_RADIUS = 0.4
# Front LiDAR: rays over LIDAR_FOV (rad) centred on the heading, range LIDAR_RANGE (m); sees the tables only.
LIDAR_BEAMS = 16
LIDAR_FOV = 3.141592653589793
LIDAR_RANGE = 2.0
'''
MARKDOWN = '''# {title}｜掴んで行先の領域へ（前方LiDAR付き）

`{source}`（{runaway}）を元にした版です（生成元 `paper_reproduction_goal/build.py`）。

走り去る版では「掴んだ位置から1.5 m以上離れる（方向は自由）」を成功にしていました。調べると、Bの把持状態ではどれも逃げ方がありましたが、使える逃げ方が状態ごとに違い、観測に台の情報がないため方策は止まっていました（Cは把持時点で衝突が避けられない状態が多数）。この版では次を変えます。
- 成功：物体を保持したまま、台車中心が行先の円（中心 `GOAL_CENTER` (0.15, −2.0)、半径 `GOAL_RADIUS` 0.4 m）の中に入り、台との間が `RUNAWAY_CLEARANCE`（0.2 m）以上。
- 観測：元の観測の後ろに、前方LiDAR（前方180°に16本、最大2 m、見えるのは台だけで壁はなし。距離/2 m、何もなければ1）と、台車座標系での行先の中心（m）を加えます（+18）。
- 報酬：離れた距離の項を、行先への進み具合（1 − 行先の境界までの距離/掴んだ位置での同じ距離、−1〜1）に置き換えます。{reward}
- 後退は{reverse}。

上記以外（接近・把持・{push}物理・行動・PPO）は元と同じです。
'''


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
    forward = task in ('AF', 'AFS', 'AFL', 'AFLT', 'AFLTC')
    nostop = task == 'AFS'
    layout = task in ('AFL', 'AFLT', 'AFLTC')
    tanh = task in ('AFLT', 'AFLTC')
    clear = task == 'AFLTC'
    task = task[0]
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

    method = (HERE / 'goal_method.py').read_text()
    checks = (HERE / 'validate_goal_common.py').read_text()
    if task in 'AB':
        runaway = {'A': 'A_I_AUTO_V5_RUNAWAY_PUSH', 'B': 'B_I_AUTO_V6_RUNAWAY2'}[task]
        put(0, MARKDOWN.format(
            title={'A': 'A-I-Auto-v5-Goal-Push', 'B': 'B-I-Auto-v6-Goal'}[task], source=source, runaway=runaway,
            reward=('重み `RUNAWAY_PROGRESS`（10）のポテンシャル差で、成功ボーナス（success_bonus）は元のまま。' if task == 'A'
                    else '重み `RUNAWAY_PROGRESS`（10）のポテンシャル差で、成功ボーナス20は元のまま。把持後に接近の項を止める規則（Runaway2）も元のまま。'),
            reverse={'A': ('不可です（下の「前進のみ」）' if forward else '元どおり可能です'), 'B': '元どおり不可です'}[task],
            push='物体の押し・' if task == 'A' else '') + (FORWARD_NOTE if forward else '') + (NOSTOP_NOTE if nostop else '')
            + (LAYOUT_NOTE if layout else '') + (TANH_NOTE if tanh else '') + (CLEAR_NOTE if clear else ''))
        if task == 'A':
            patch(1, "TASK_MODE = 'A_I_AUTO_V5_RUNAWAY_PUSH'\n",
                  "RUNAWAY_MODE = 'A_I_AUTO_V5_RUNAWAY_PUSH'  # drive-away rules (comparison fixtures)\n"
                  "TASK_MODE = RUNAWAY_MODE + '_GOAL'\n")
            patch(1, "LEGACY_MODE = TASK_MODE.replace(", "LEGACY_MODE = RUNAWAY_MODE.replace(")
            patch(1, "BASE_MODE = TASK_MODE.removesuffix('_PUSH')", "BASE_MODE = RUNAWAY_MODE.removesuffix('_PUSH')")
            patch(1, "RUNAWAY_PROGRESS = 10.0\n", "RUNAWAY_PROGRESS = 10.0\n" + SETTINGS)
            if forward:
                patch(1, "TASK_MODE = RUNAWAY_MODE + '_GOAL'\n",
                      "GOAL_MODE = RUNAWAY_MODE + '_GOAL'  # goal rules with reverse driving (comparison fixtures)\n"
                      "TASK_MODE = GOAL_MODE + '_FORWARD'  # forward-only base: linear command (a0+1)/2 as in B and C\n")
            if nostop:
                patch(1, "TASK_MODE = GOAL_MODE + '_FORWARD'  # forward-only base: linear command (a0+1)/2 as in B and C\n",
                      "FORWARD_MODE = GOAL_MODE + '_FORWARD'  # forward-only base (comparison fixtures)\n"
                      "TASK_MODE = FORWARD_MODE + '_NOSTOP'  # stop penalty before the grasp\n")
                patch(1, "LIDAR_RANGE = 2.0\n", "LIDAR_RANGE = 2.0\n" + SETTINGS_NOSTOP)
            if layout:
                patch(1, "TASK_MODE = GOAL_MODE + '_FORWARD'  # forward-only base: linear command (a0+1)/2 as in B and C\n",
                      "FORWARD_MODE = GOAL_MODE + '_FORWARD'  # forward-only base (comparison fixtures)\n"
                      "TASK_MODE = FORWARD_MODE + '_LAYOUT'  # random table, object, start and goal per episode\n")
                patch(1, "LIDAR_RANGE = 2.0\n", "LIDAR_RANGE = 2.0\n" + SETTINGS_LAYOUT)
            if tanh:
                patch(1, "TASK_MODE = FORWARD_MODE + '_LAYOUT'  # random table, object, start and goal per episode\n",
                      "LAYOUT_MODE = FORWARD_MODE + '_LAYOUT'  # random layout, linear command (comparison fixtures)\n"
                      "TASK_MODE = LAYOUT_MODE + '_TANH'  # forward command (tanh(a0)+1)/2 of the raw a0\n")
            if clear:
                patch(1, "TASK_MODE = LAYOUT_MODE + '_TANH'  # forward command (tanh(a0)+1)/2 of the raw a0\n",
                      "TANH_MODE = LAYOUT_MODE + '_TANH'  # smooth forward command (comparison fixtures)\n"
                      "TASK_MODE = TANH_MODE + '_CLEAR'  # start and goal at least 0.5 m from the tables\n")
                patch(1, "LAYOUT_GOAL_DISTANCE = (1.5, 2.5)\n", "LAYOUT_GOAL_DISTANCE = (1.5, 2.5)\n" + SETTINGS_CLEAR)
        else:
            patch(1, "TASK_MODE = 'B_I_AUTO_V6_RUNAWAY2'\n",
                  "RUNAWAY_MODE = 'B_I_AUTO_V6_RUNAWAY2'  # drive-away rules (comparison fixtures)\n"
                  "TASK_MODE = RUNAWAY_MODE + '_GOAL'\n")
            patch(1, "RUNAWAY_SUCCESS_BONUS = 20.0  # paid at success\n", "RUNAWAY_SUCCESS_BONUS = 20.0  # paid at success\n" + SETTINGS)
        patch(4, "class BatchedPaperAB(BatchedMobileManipEnv):\n    def __init__(self,n,device,config,kin,geometry,mode,seed=42):\n        task_mode=mode\n",
              method + "\n\nclass BatchedPaperAB(BatchedMobileManipEnv):\n    def __init__(self,n,device,config,kin,geometry,mode,seed=42):\n"
              "        # Goal region (suffix _GOAL on a drive-away mode): LiDAR and region set before the first observation.\n"
              "        goal_mode=mode\n        self.task_goal=mode.endswith('_GOAL')\n        mode=mode.removesuffix('_GOAL')\n"
              "        if self.task_goal:\n            init_goal(self,device)\n"
              "        task_mode=mode\n")
        patch(4, "        self.observation_space=spaces.Box(-np.inf,np.inf,((35 if automatic else 36) if mode=='A' else 23,),np.float32)\n",
              "        self.observation_space=spaces.Box(-np.inf,np.inf,((35 if automatic else 36) if mode=='A' else 23,),np.float32)\n"
              "        if self.task_goal:\n"
              "            if not self.task_runaway:\n                raise ValueError('_GOAL needs a drive-away (_RUNAWAY) mode')\n"
              "            self.mode=goal_mode\n"
              "            self.observation_space=spaces.Box(-np.inf,np.inf,(self.observation_space.shape[0]+self.lidar_angles.numel()+2,),np.float32)\n")
        if task == 'A':
            patch(4, "                    second=second+torch.where(self.grasped,self.runaway_progress*away/self.runaway_distance,0.)\n",
                  "                    progress=goal_progress(self) if self.task_goal else away/self.runaway_distance\n"
                  "                    second=second+torch.where(self.grasped,self.runaway_progress*progress,0.)\n")
        else:
            patch(4, "                grip=grip+torch.where(self.grasped,self.runaway_progress*away/self.runaway_distance,0.)\n",
                  "                progress=goal_progress(self) if self.task_goal else away/self.runaway_distance\n"
                  "                grip=grip+torch.where(self.grasped,self.runaway_progress*progress,0.)\n")
        patch(4, "                success=held&(away>=self.runaway_distance)&(self.clearance()>=self.runaway_clearance)\n",
              "                reached=in_goal(self) if self.task_goal else away>=self.runaway_distance\n"
              "                success=held&reached&(self.clearance()>=self.runaway_clearance)\n")
        patch(4, "        return torch.cat(fields,-1).float()\n\n    def task_finish",
              "        if self.task_goal:\n            fields=(*fields,*goal_observation(self))\n"
              "        return torch.cat(fields,-1).float()\n\n    def task_finish")
        text = get(7)
        if task == 'A':
            text = replace_in_functions(text, ('validate_runaway', 'validate_push'), 'TASK_MODE', 'RUNAWAY_MODE')
        else:
            text = replace_in_functions(text, ('validate_runaway2',), 'TASK_MODE', 'RUNAWAY_MODE')
        goal_checks = (HERE / 'validate_goal_ab.py').read_text()
        if forward:
            # Forward-only (suffix _FORWARD after _GOAL): parsed first, then the goal version as before.
            patch(4, "        goal_mode=mode\n        self.task_goal=mode.endswith('_GOAL')\n",
                  "        goal_mode=mode\n"
                  "        # Forward-only base (suffix _FORWARD on a goal mode): linear command (a0+1)/2 as in B and C.\n"
                  "        self.task_forward=mode.endswith('_FORWARD')\n        mode=mode.removesuffix('_FORWARD')\n"
                  "        self.task_goal=mode.endswith('_GOAL')\n"
                  "        if self.task_forward and not self.task_goal:\n"
                  "            raise ValueError('_FORWARD needs a goal (_GOAL) mode')\n")
            patch(4, "        if self.paper=='A':\n            return action[:,:2]\n",
                  "        if self.paper=='A' and not getattr(self,'task_forward',False):\n            return action[:,:2]\n")
            goal_checks = goal_checks.replace('TASK_MODE', 'GOAL_MODE')
            forward_checks = (HERE / 'validate_goal_forward.py').read_text()
            goal_checks += '\n\n' + (forward_checks.replace('TASK_MODE', 'FORWARD_MODE') if nostop or layout else forward_checks)
        if nostop:
            patch(4, "        goal_mode=mode\n        # Forward-only base",
                  "        goal_mode=mode\n"
                  "        # Stop penalty before the grasp (suffix _NOSTOP on a forward-only goal mode).\n"
                  "        self.task_nostop=mode.endswith('_NOSTOP')\n        mode=mode.removesuffix('_NOSTOP')\n"
                  "        if self.task_nostop and not mode.endswith('_GOAL_FORWARD'):\n"
                  "            raise ValueError('_NOSTOP needs a forward-only goal (_GOAL_FORWARD) mode')\n"
                  "        # Forward-only base")
            patch(4, "            self.mode=goal_mode\n",
                  "            self.mode=goal_mode\n"
                  "            if self.task_nostop:\n                init_stop(self)\n")
            patch(4, "        self.reward_weights=resolve_reward_weights(self.paper,overrides)\n",
                  "        self.reward_weights=resolve_reward_weights(self.paper,overrides)\n"
                  "        if getattr(self,'task_nostop',False):\n            check_stop(self)\n")
            patch(4, "        terms=(*terms[:-1],terms[-1]-w['unsafe_penalty']*unsafe)\n",
                  "        terms=(*terms[:-1],terms[-1]-w['unsafe_penalty']*unsafe)\n"
                  "        if getattr(self,'task_nostop',False):\n"
                  "            terms=(*terms[:-1],terms[-1]-stop_penalty(self))\n")
            patch(4, "\n\nclass BatchedPaperAB(BatchedMobileManipEnv):\n",
                  "\n\n" + (HERE / 'nostop_method.py').read_text() + "\n\nclass BatchedPaperAB(BatchedMobileManipEnv):\n")
            goal_checks += '\n\n' + (HERE / 'validate_goal_nostop.py').read_text()
        if layout:
            patch(4, "        goal_mode=mode\n        # Forward-only base",
                  "        goal_mode=mode\n"
                  "        # Random layout per episode (suffix _LAYOUT on a forward-only goal mode).\n"
                  "        self.task_layout=mode.endswith('_LAYOUT')\n        mode=mode.removesuffix('_LAYOUT')\n"
                  "        if self.task_layout and not mode.endswith('_GOAL_FORWARD'):\n"
                  "            raise ValueError('_LAYOUT needs a forward-only goal (_GOAL_FORWARD) mode')\n"
                  "        # Forward-only base")
            patch(4, "            self.mode=goal_mode\n",
                  "            self.mode=goal_mode\n"
                  "            if self.task_layout:\n                init_layout(self)\n                self.reset()\n")
            patch(4, "        pose=centre+jitter*noise[...,:3]\n",
                  "        pose=centre+jitter*noise[...,:3]\n"
                  "        if getattr(self,'layout_ready',False):\n            pose=layout_reset(self,pose,mask)\n")
            # The object start is per lane in this mode ([N,3]); same values for the fixed [3] start.
            patch(4, "box=rectangle(rotate(-yaw,self.initial_object[:2]-ee),self.initial_object[2]-yaw,self.sweep.size)",
                  "box=rectangle(rotate(-yaw,self.initial_object[...,None,:2]-ee),self.initial_object[...,None,2]-yaw,self.sweep.size)")
            patch(4, "object_shift=(self.object_pose[:,:2]-self.initial_object[:2]).norm(dim=-1))\n",
                  "object_shift=(self.object_pose[:,:2]-self.initial_object[...,:2]).norm(dim=-1))\n"
                  "        if getattr(self,'layout_ready',False):\n"
                  "            extras.update(goal_center=self.goal_center,layout_transform=self.layout_transform,\n"
                  "                          initial_object=self.initial_object,layout_goal_fallback=self.layout_goal_fallback)\n")
            patch(4, "\n\nclass BatchedPaperAB(BatchedMobileManipEnv):\n",
                  "\n\n" + (HERE / 'layout_method.py').read_text() + "\n\nclass BatchedPaperAB(BatchedMobileManipEnv):\n")
            layout_checks = (HERE / 'validate_goal_layout.py').read_text()
            goal_checks += '\n\n' + (layout_checks.replace('TASK_MODE', 'LAYOUT_MODE') if tanh else layout_checks)
        if tanh:
            patch(4, "        goal_mode=mode\n        # Random layout",
                  "        goal_mode=mode\n"
                  "        # Smooth forward command (suffix _TANH on a forward-only goal mode): (tanh(a0)+1)/2 of the raw a0.\n"
                  "        self.task_tanh=mode.endswith('_TANH')\n        mode=mode.removesuffix('_TANH')\n"
                  "        if self.task_tanh and not mode.endswith(('_GOAL_FORWARD','_GOAL_FORWARD_LAYOUT')):\n"
                  "            raise ValueError('_TANH needs a forward-only goal (_GOAL_FORWARD) mode')\n"
                  "        # Random layout")
            patch(4, "        action=action.to(dtype=self.opening.dtype).clamp(-1.,1.)\n",
                  "        raw=action.to(dtype=self.opening.dtype)  # unclamped; only the _TANH forward command reads it\n"
                  "        action=raw.clamp(-1.,1.)\n")
            patch(4, "        speed,total=self.drive.begin_control(self.drive_command(action))\n",
                  "        speed,total=self.drive.begin_control(self.drive_command(action,raw))\n")
            patch(4, "    def drive_command(self,action):\n        if self.paper=='A' and not getattr(self,'task_forward',False):\n            return action[:,:2]\n",
                  "    def drive_command(self,action,raw=None):\n        if self.paper=='A' and not getattr(self,'task_forward',False):\n            return action[:,:2]\n"
                  "        if getattr(self,'task_tanh',False):\n"
                  "            a0=(action if raw is None else raw)[:,0]\n"
                  "            return torch.stack(((a0.tanh()+1.)*.5,action[:,1]),-1)\n")
            tanh_checks = (HERE / 'validate_goal_tanh.py').read_text()
            goal_checks += '\n\n' + (tanh_checks.replace('TASK_MODE', 'TANH_MODE') if clear else tanh_checks)
        if clear:
            patch(4, "        goal_mode=mode\n        # Smooth forward command",
                  "        goal_mode=mode\n"
                  "        # Start and goal clearance (suffix _CLEAR on a layout mode).\n"
                  "        self.task_clear=mode.endswith('_CLEAR')\n        mode=mode.removesuffix('_CLEAR')\n"
                  "        if self.task_clear and not mode.endswith(('_GOAL_FORWARD_LAYOUT','_GOAL_FORWARD_LAYOUT_TANH')):\n"
                  "            raise ValueError('_CLEAR needs a layout (_GOAL_FORWARD_LAYOUT) mode')\n"
                  "        # Smooth forward command")
            patch(4, "                init_layout(self)\n                self.reset()\n",
                  "                init_layout(self)\n"
                  "                if self.task_clear:\n                    init_start_clearance(self)\n"
                  "                self.reset()\n")
            patch(4, "            pose=layout_reset(self,pose,mask)\n",
                  "            pose=layout_reset(self,pose,mask)\n"
                  "        if getattr(self,'task_clear',False) and hasattr(self,'start_fallback'):\n"
                  "            noise,pose=more_start_proposals(self,noise,pose,centre,jitter)\n")
            patch(4, "        collision=polygons_overlap(parts.unsqueeze(-3),self.drive.tables).any(dim=(-1,-2))\n",
                  "        if getattr(self,'task_clear',False) and hasattr(self,'start_fallback'):\n"
                  "            collision,start_gap=start_geometry(self,parts)\n"
                  "        else:\n"
                  "            collision=polygons_overlap(parts.unsqueeze(-3),self.drive.tables).any(dim=(-1,-2))\n")
            patch(4, "        valid &= ~collision&~polygons_overlap(box,sensor)\n",
                  "        valid &= ~collision&~polygons_overlap(box,sensor)\n"
                  "        if getattr(self,'task_clear',False) and hasattr(self,'start_fallback'):\n"
                  "            valid &= start_gap>=self.layout_start_clearance\n"
                  "            self.start_fallback=torch.where(mask,(~valid.any(-1)).long(),self.start_fallback)\n")
            patch(4, "initial_object=self.initial_object,layout_goal_fallback=self.layout_goal_fallback)\n",
                  "initial_object=self.initial_object,layout_goal_fallback=self.layout_goal_fallback)\n"
                  "            if getattr(self,'task_clear',False):\n"
                  "                extras.update(start_fallback=self.start_fallback)\n")
            patch(4, "\n\nclass BatchedPaperAB(BatchedMobileManipEnv):\n",
                  "\n\n" + (HERE / 'start_clearance_method.py').read_text() + "\n\nclass BatchedPaperAB(BatchedMobileManipEnv):\n")
            goal_checks += '\n\n' + (HERE / 'validate_goal_clear.py').read_text()
        put(7, text + '\n\n' + checks + '\n\n' + goal_checks)
        last = {'A': "    report['push']=validate_push(DEVICE)\n", 'B': "    report['runaway2']=validate_runaway2(DEVICE)\n"}[task]
        patch(8, last, last + "    report['goal']=validate_goal(DEVICE)\n"
              + ("    report['forward']=validate_forward(DEVICE)\n" if forward else '')
              + ("    report['nostop']=validate_nostop(DEVICE)\n" if nostop else '')
              + ("    report['layout']=validate_layout(DEVICE)\n" if layout else '')
              + ("    report['tanh']=validate_tanh(DEVICE)\n" if tanh else '')
              + ("    report['clear']=validate_clear(DEVICE)\n" if clear else ''))
    else:
        put(0, MARKDOWN.format(
            title='C-IR-Auto-Forward-v5-Goal', source=source, runaway='C_IR_AUTO_FORWARD_V5_RUNAWAY',
            reward='退避のポテンシャル Φ=min(進み具合（0〜1）, 台との間/0.2) の重み5・γ0.99と成功ボーナス10は元のまま。',
            reverse='元どおり不可です（前進のみ）', push=''))
        patch(1, "TASK_MODE = 'C_IR_AUTO_FORWARD_V5_RUNAWAY'\n",
              "RUNAWAY_MODE = 'C_IR_AUTO_FORWARD_V5_RUNAWAY'  # drive-away rules (comparison fixtures)\n"
              "TASK_MODE = RUNAWAY_MODE + '_GOAL'\n")
        patch(1, "LEGACY_MODE = TASK_MODE.removesuffix('_RUNAWAY')", "LEGACY_MODE = RUNAWAY_MODE.removesuffix('_RUNAWAY')")
        patch(1, "RUNAWAY_CLEARANCE = 0.2\n", "RUNAWAY_CLEARANCE = 0.2\n" + SETTINGS)
        patch(4, "class BatchedMobileManipEnv:\n", method + "\n\nclass BatchedMobileManipEnv:\n")
        patch(4, "    def __init__(self,n,device,config,kin,geometry,mode,seed=42):\n        base_mode=mode.removesuffix('_RUNAWAY')\n",
              "    def __init__(self,n,device,config,kin,geometry,mode,seed=42):\n"
              "        # Goal region (suffix _GOAL on the drive-away mode).\n"
              "        goal_mode=mode\n        task_goal=mode.endswith('_GOAL')\n        mode=mode.removesuffix('_GOAL')\n"
              "        base_mode=mode.removesuffix('_RUNAWAY')\n")
        patch(4, "        self.observation_space=spaces.Box(-np.inf,np.inf,(16,),np.float32)\n",
              "        self.observation_space=spaces.Box(-np.inf,np.inf,(16,),np.float32)\n"
              "        self.task_goal=task_goal\n"
              "        if task_goal:\n"
              "            if not self.task_runaway:\n                raise ValueError('_GOAL needs the drive-away (_RUNAWAY) mode')\n"
              "            self.mode=goal_mode\n"
              "            init_goal(self,device)\n"
              "            self.observation_space=spaces.Box(-np.inf,np.inf,(16+self.lidar_angles.numel()+2,),np.float32)\n")
        patch(4, "        return torch.cat(obs,-1).float()\n\n    def clearance",
              "        if self.task_goal:\n            obs+=goal_observation(self)\n"
              "        return torch.cat(obs,-1).float()\n\n    def clearance")
        patch(4, "                success=self.grasped&(disp>=self.retreat.distance)&(clear>=self.retreat.clearance)\n",
              "                reached=in_goal(self) if self.task_goal else disp>=self.retreat.distance\n"
              "                success=self.grasped&reached&(clear>=self.retreat.clearance)\n")
        patch(4, "        progress=potential(displacement,clearance,self.retreat)\n",
              "        progress=(torch.minimum(goal_progress(self).clamp(0,1),(clearance/self.retreat.clearance).clamp(0,1))\n"
              "                  if self.task_goal else potential(displacement,clearance,self.retreat))\n")
        text = get(7)
        text = replace_in_functions(text, ('validate_runaway',), 'TASK_MODE', 'RUNAWAY_MODE')
        # Statistics fixtures: lane 3 (success) holds the object inside the region; names of the added observations.
        text = patch_once(text, "    env.grasp_base[5]=env.drive.pose[5]\n",
                          "    env.grasp_base[5]=env.drive.pose[5]\n"
                          "    if getattr(env,'task_goal',False):\n"
                          "        env.drive.pose[3,:2]=env.goal_center  # goal region: success inside the region\n")
        text = patch_once(text, "            'grasp_base_x_m','grasp_base_y_m')\n",
                          "            'grasp_base_x_m','grasp_base_y_m')\n"
                          "if TASK_MODE.endswith('_GOAL'):\n"
                          "    OBS_FIELDS=OBS_FIELDS+tuple(f'lidar_{i}' for i in range(LIDAR_BEAMS))+('goal_base_x_m','goal_base_y_m')\n")
        put(7, text + '\n\n' + checks + '\n\n' + (HERE / 'validate_goal_c.py').read_text())
        text = get(8)
        n = text.count("runaway=validate_runaway(DEVICE)")
        text = patch_once(text, "runaway=validate_runaway(DEVICE)", "runaway=validate_runaway(DEVICE),goal=validate_goal(DEVICE)", n)
        text = patch_once(text, "runaway=validate_runaway('cpu')", "runaway=validate_runaway('cpu'),goal=validate_goal('cpu')")
        text = patch_once(text, "Path('forward_v5_runaway_validation')", "Path('forward_v5_goal_validation')")
        text = patch_once(text, "_v5_runaway_{datetime.now()", "_v5_goal_{datetime.now()")
        put(8, text)
    (ROOT / target).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return ROOT / target


if __name__ == '__main__':
    for task in sys.argv[1:] or TARGETS:
        print(build(task))

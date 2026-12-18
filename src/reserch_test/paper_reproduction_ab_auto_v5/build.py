"""Generate A-I-Auto-v5 / B-I-Auto-v5 from the v4 Notebooks (kept unchanged).

One change per task against v4 (user instruction 2026-12-19, after the v4 runs). PPO (target_kl
0.02), the v4 weights, the IR break-beam closure, finger stop, observations, actions, events and
bonuses are unchanged.
 A: the continuous transport terms (transport_heading*cos(heading to the destination)
    + transport_object*exp(-2|object-destination|^2) + transport_goal*exp(-|destination-base|^2))
    become the potential difference of Phi=[stage in {2,3}]*(the same sum), added to the second
    shaping potential. In v4 every grasp was held still ~15-23 s until timeout; the terms paid
    each step without progress (+5.8 per evaluation episode). support_bonus and release_bonus stay.
 B: the pre-grasp penalty -pregrasp_penalty*(angle error + 10*distance) inside 0.1 m of the guide
    point becomes the potential difference of Phi=[distance<=0.1]*(the same value), added to the
    first shaping potential. In v4 the gripper waited 0.13-0.17 m from the object, just outside
    the 0.1 m step of about -1 per step.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGETS = {
    'A': ('reproduction_A_jung_inequality_auto_v4_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v5_fast_gpu.ipynb', 'A-I-Auto-v5 — jung'),
    'B': ('reproduction_B_fastgrasp_inequality_auto_v4_fast_gpu.ipynb', 'reproduction_B_fastgrasp_inequality_auto_v5_fast_gpu.ipynb', 'B-I-Auto-v5 — fastgrasp'),
}
INTRO = '''# {title} — IRビーム自動閉鎖・ポテンシャル型報酬・PPOのtarget_kl

`{source}`（v4）を元にした改良系列です（生成元 `paper_reproduction_ab_auto_v5/build.py`）。v4との違いは次の1点です。
{note}

PPO（target_kl 0.02）、v4の重み、IRブレークビームによる自動閉鎖、指が物体の幅で止まる処理、事象の報酬（把持・支持・解放・成功）、観測・行動・物理は v4 と同じです。
'''
NOTES = {
    'A': '- 搬送中の連続項（置き場所への向き cos、物体と置き場所の近さ、置き場所の近さ）を、Φ=[段階2・3]×（同じ和）のポテンシャル差にしました。2つ目のシェーピングのポテンシャルに足しています。v4では把持した話がすべて約15〜23 s保持したまま止まってタイムアウトしました。これらの項は進まなくても毎ステップ入りました（評価1話平均+5.8）。support_bonus・release_bonus はそのままです。',
    'B': '- ガイド点から0.1 m以内の把持前の罰 −pregrasp_penalty×(角度誤差＋10×距離) を、Φ=[距離≤0.1]×（同じ値）のポテンシャル差にしました。1つ目のシェーピングのポテンシャルに足しています。v4では手先が、毎ステップ約−1の段差が始まる0.1 mのすぐ外、0.13〜0.17 mで待ちました。',
}


def patch_once(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError((old[:80], text.count(old)))
    return text.replace(old, new)


def build(task):
    source, target, title = TARGETS[task]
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

    put(0, INTRO.format(title=title, source=source, note=NOTES[task]))
    patch(1, f"TASK_MODE = '{task}_I_AUTO_V4'\n", f"TASK_MODE = '{task}_I_AUTO_V5'\n")
    patch(4, "        version4=mode.endswith('_AUTO_V4')\n"
             "        version3=mode.endswith(('_AUTO_V3','_AUTO_V4'))\n        version2=mode.endswith(('_AUTO_V2','_AUTO_V3','_AUTO_V4'))\n"
             "        mode=mode.removesuffix('_V2').removesuffix('_V3').removesuffix('_V4')\n",
          "        version5=mode.endswith('_AUTO_V5')\n"
          "        version4=mode.endswith(('_AUTO_V4','_AUTO_V5'))\n"
          "        version3=mode.endswith(('_AUTO_V3','_AUTO_V4','_AUTO_V5'))\n"
          "        version2=mode.endswith(('_AUTO_V2','_AUTO_V3','_AUTO_V4','_AUTO_V5'))\n"
          "        mode=mode.removesuffix('_V2').removesuffix('_V3').removesuffix('_V4').removesuffix('_V5')\n")
    patch(4, "        self.auto_v4=version4\n", "        self.auto_v4=version4\n        self.auto_v5=version5\n")
    if task == 'A':
        patch(4, "            return torch.stack((approach,w['detection']*self.detected.to(d.dtype)),-1)\n",
              "            second=w['detection']*self.detected.to(d.dtype)\n"
              "            if getattr(self,'auto_v5',False):\n"
              "                # v5: the continuous transport terms as a potential while carrying (stage 2-3).\n"
              "                base=self.drive.pose\n"
              "                goal=self.destination-base[:,:2]\n"
              "                heading=wrap_angle(torch.atan2(goal[:,1],goal[:,0])-base[:,2])\n"
              "                carry=w['transport_heading']*heading.cos()+w['transport_object']*torch.exp(-2*(self.object_pose[:,:2]-self.destination).square().sum(-1))\\\n"
              "                     +w['transport_goal']*torch.exp(-goal.square().sum(-1))\n"
              "                second=second+torch.where((self.stage==2)|(self.stage==3),carry,0.)\n"
              "            return torch.stack((approach,second),-1)\n")
        patch(4, "                   transport*(w['transport_heading']*heading.cos()+w['transport_object']*torch.exp(-2*(self.object_pose[:,:2]-self.destination).square().sum(-1))\n"
                 "                     +w['transport_goal']*torch.exp(-goal.square().sum(-1))+w['support_bonus']",
              "                   transport*((0. if getattr(self,'auto_v5',False) else w['transport_heading']*heading.cos()+w['transport_object']*torch.exp(-2*(self.object_pose[:,:2]-self.destination).square().sum(-1))\n"
              "                     +w['transport_goal']*torch.exp(-goal.square().sum(-1)))+w['support_bonus']")
    else:
        patch(4, "                first=first-self.approach_ring_potential*gd.clamp_max(.25)\n            return torch.stack((first,grip),-1)\n",
              "                first=first-self.approach_ring_potential*gd.clamp_max(.25)\n"
              "            if getattr(self,'auto_v5',False):\n"
              "                # v5: the pre-grasp penalty inside 0.1 m as a potential (no per-step cost of staying).\n"
              "                angle=wrap_angle(yaw-self.guide[:,2]).abs()\n"
              "                first=first+torch.where(gd<=.1,-w['pregrasp_penalty']*(angle+10*gd),0.)\n"
              "            return torch.stack((first,grip),-1)\n")
        patch(4, "                   torch.where(gd<=.1,-w['pregrasp_penalty']*(angle+10*gd),0.),\n",
              "                   (torch.zeros_like(gd) if getattr(self,'auto_v5',False) else torch.where(gd<=.1,-w['pregrasp_penalty']*(angle+10*gd),0.)),\n")
    # The v4 fixtures keep testing the v4 mode (TASK_MODE is now v5).
    text = get(7)
    start = text.index('def validate_auto_v4(')
    body = text[start:].replace('TASK_MODE', 'V4_MODE')
    body = body.replace("    v3_mode=V4_MODE.replace('_V4','_V3')\n",
                        "    V4_MODE=TASK_MODE.replace('_V5','_V4')\n    v3_mode=V4_MODE.replace('_V4','_V3')\n", 1)
    if 'V4_MODE=TASK_MODE' not in body:
        raise ValueError('v4 fixture layout changed')
    put(7, text[:start] + body)
    patch(7, "    env=make_batch(2,device,TASK_MODE.replace('_V4','_V3'),SEED)\n",
          "    env=make_batch(2,device,TASK_MODE.replace('_V5','_V4').replace('_V4','_V3'),SEED)\n")
    put(7, get(7) + '\n\n' + (HERE / 'validate_auto_v5.py').read_text())
    patch(8, "    report['auto_v4']=validate_auto_v4(DEVICE)\n",
          "    report['auto_v4']=validate_auto_v4(DEVICE)\n    report['auto_v5']=validate_auto_v5(DEVICE)\n")
    (ROOT / target).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return ROOT / target


if __name__ == '__main__':
    for task in sys.argv[1:] or TARGETS:
        print(build(task))

"""Generate B-I-Auto-v6 from the B-I-Auto-v5 Notebook (kept unchanged).

One change against v5 (user instruction 2026-12-19, after the v5 run): the per-step holding terms
hold*(seconds held)+held*[held] become the potential difference of
Phi=hold*min(seconds held, 2 s)+held*[held], added to the gripper shaping potential.
In v5 the success (held >= 2 s and object > 0.15 m from its start) ends the episode, there is no
success bonus, and the holding terms grew with each held second: the final policy held ~12 s,
moved the object 0.08 m and timed out (holding terms 1,921 per evaluation episode; 13/20 successes
at 0.5M transitions, 0 at 3M). With the potential a whole hold pays at most hold*2+held, the
2 s cap being the success hold time; dropping the object takes it back. PPO, the v5 weights,
IR closure, observations, actions, physics and the success rule are unchanged.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = 'reproduction_B_fastgrasp_inequality_auto_v5_fast_gpu.ipynb'
TARGET = 'reproduction_B_fastgrasp_inequality_auto_v6_fast_gpu.ipynb'
INTRO = '''# B-I-Auto-v6 — fastgrasp — IRビーム自動閉鎖・ポテンシャル型報酬・PPOのtarget_kl

`{source}`（v5）を元にした改良系列です（生成元 `paper_reproduction_b_auto_v6/build.py`）。v5との違いは次の1点です。
- 保持中の毎ステップ項 hold×保持秒数＋held×[保持中] を、Φ=hold×min(保持秒数, 2 s)＋held×[保持中] のポテンシャル差にしました。グリッパのシェーピングのポテンシャルに足しています。v5では成功（2 s以上保持し、物体が初期位置から0.15 m超）で話が終わり、成功ボーナスはなく、保持項は保持が長いほど大きくなりました。最終方策は約12 s保持し、物体を0.08 m動かしただけで時間切れになりました（保持項は評価1話平均1,921。50万遷移では20話中13話成功、300万遷移では0）。上限2 sは成功の保持時間と同じです。1回の保持で得られる量は最大 hold×2＋held で、物体を離すと戻ります。

PPO（target_kl 0.02）、v5の重み、IRブレークビームによる自動閉鎖、観測・行動・物理・成功条件は v5 と同じです。
'''


def patch_once(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError((old[:80], text.count(old)))
    return text.replace(old, new)


def build():
    nb = json.loads((ROOT / SOURCE).read_text())
    cells = nb['cells']
    get = lambda i: ''.join(cells[i]['source'])

    def put(i, text):
        if cells[i]['cell_type'] == 'code':
            compile(text, f'cell {i}', 'exec')
            cells[i].update(execution_count=None, outputs=[])
        cells[i]['source'] = text.splitlines(keepends=True)

    def patch(i, old, new, count=1):
        put(i, patch_once(get(i), old, new, count))

    put(0, INTRO.format(source=SOURCE))
    patch(1, "TASK_MODE = 'B_I_AUTO_V5'\n", "TASK_MODE = 'B_I_AUTO_V6'\n")
    patch(4, "        version5=mode.endswith('_AUTO_V5')\n"
             "        version4=mode.endswith(('_AUTO_V4','_AUTO_V5'))\n"
             "        version3=mode.endswith(('_AUTO_V3','_AUTO_V4','_AUTO_V5'))\n"
             "        version2=mode.endswith(('_AUTO_V2','_AUTO_V3','_AUTO_V4','_AUTO_V5'))\n"
             "        mode=mode.removesuffix('_V2').removesuffix('_V3').removesuffix('_V4').removesuffix('_V5')\n",
          "        version6=mode.endswith('_AUTO_V6')\n"
          "        version5=mode.endswith(('_AUTO_V5','_AUTO_V6'))\n"
          "        version4=mode.endswith(('_AUTO_V4','_AUTO_V5','_AUTO_V6'))\n"
          "        version3=mode.endswith(('_AUTO_V3','_AUTO_V4','_AUTO_V5','_AUTO_V6'))\n"
          "        version2=mode.endswith(('_AUTO_V2','_AUTO_V3','_AUTO_V4','_AUTO_V5','_AUTO_V6'))\n"
          "        mode=mode.removesuffix('_V2').removesuffix('_V3').removesuffix('_V4').removesuffix('_V5').removesuffix('_V6')\n")
    patch(4, "        self.auto_v5=version5\n", "        self.auto_v5=version5\n        self.auto_v6=version6\n")
    patch(4, "                first=first+torch.where(gd<=.1,-w['pregrasp_penalty']*(angle+10*gd),0.)\n"
             "            return torch.stack((first,grip),-1)\n",
          "                first=first+torch.where(gd<=.1,-w['pregrasp_penalty']*(angle+10*gd),0.)\n"
          "            if getattr(self,'auto_v6',False):\n"
          "                # v6: the holding terms as a potential capped at the 2 s success hold time.\n"
          "                grip=grip+w['hold']*self.hold.clamp_max(2.)+w['held']*self.grasped.to(grip.dtype)\n"
          "            return torch.stack((first,grip),-1)\n")
    patch(4, "                   +w['hold']*self.hold+w['held']*held,\n",
          "                   +(torch.zeros_like(gd) if getattr(self,'auto_v6',False) else w['hold']*self.hold+w['held']*held),\n")
    # Older fixtures keep testing their own modes (TASK_MODE is now v6).
    patch(7, "TASK_MODE.replace('_V5',", "TASK_MODE.replace('_V6','_V5').replace('_V5',", count=3)
    put(7, get(7) + '\n\n' + (HERE / 'validate_auto_v6.py').read_text())
    patch(8, "    report['auto_v5']=validate_auto_v5(DEVICE)\n",
          "    report['auto_v5']=validate_auto_v5(DEVICE)\n    report['auto_v6']=validate_auto_v6(DEVICE)\n")
    (ROOT / TARGET).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return ROOT / TARGET


if __name__ == '__main__':
    print(build())

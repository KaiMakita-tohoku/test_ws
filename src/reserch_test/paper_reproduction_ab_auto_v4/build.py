"""Generate A-I-Auto-v4 / B-I-Auto-v4 from the v3 Notebooks (kept unchanged).

One change per task against v3 (user instruction 2026-12-19, after the v3 runs). PPO (target_kl
0.02), the IR break-beam closure, finger stop, observations, actions and the other rewards are
unchanged.
 A: the approach potential Phi=0.5*exp(-25d^2)+0.5*exp(-d^2) is multiplied by
    APPROACH_POTENTIAL_SCALE (default 10). In v3 the whole approach was worth at most ~1 per
    episode (evaluation sum +0.31) and the gripper never reached the object (median 0.47 m).
    Scale 1 reproduces v3.
 B: the per-step approach_velocity term, 0.1*exp(min(speed,3)) while the gripper is within 0.25 m
    of the guide point, is replaced by the potential difference of
    -APPROACH_RING_POTENTIAL*min(distance,0.25) (default 20: +5 from 0.25 m to the object),
    added to the first shaping potential. In v3 the term paid +0.1 per step even standing still
    (+20.7 per evaluation episode) and the gripper waited 0.12-0.14 m from the object, just
    outside the pre-grasp penalty that starts at 0.1 m.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGETS = {
    'A': ('reproduction_A_jung_inequality_auto_v3_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v4_fast_gpu.ipynb', 'A-I-Auto-v4 — jung'),
    'B': ('reproduction_B_fastgrasp_inequality_auto_v3_fast_gpu.ipynb', 'reproduction_B_fastgrasp_inequality_auto_v4_fast_gpu.ipynb', 'B-I-Auto-v4 — fastgrasp'),
}
INTRO = '''# {title} — IRビーム自動閉鎖・ポテンシャル型報酬・PPOのtarget_kl

`{source}`（v3）を元にした改良系列です（生成元 `paper_reproduction_ab_auto_v4/build.py`）。v3との違いは次の1点です。
{note}

PPO（target_kl 0.02）、IRブレークビームによる自動閉鎖、指が物体の幅で止まる処理、その他の報酬・観測・行動・物理は v3 と同じです。
'''
NOTES = {
    'A': '- 接近のポテンシャル Φ=0.5·exp(−25d²)+0.5·exp(−d²) を `APPROACH_POTENTIAL_SCALE` 倍（既定10）にしました。v3では接近全体で1話最大約1にしかならず（評価の合計+0.31）、手先が物体に届きませんでした（中央値0.47 m）。1にするとv3と同じです。',
    'B': '- 手先がガイド点から0.25 m以内のときに毎ステップ 0.1·exp(min(速さ,3)) を払う approach_velocity 項を、−`APPROACH_RING_POTENTIAL`·min(距離, 0.25) のポテンシャル差に替えました（既定20：0.25 mから物体まで詰めると+5）。1つ目のシェーピングのポテンシャルに足しています。v3ではこの項が止まっていても毎ステップ+0.1を払い（評価1話平均+20.7）、手先は0.1 mから始まる把持前の罰のすぐ外、0.12〜0.14 mで待ちました。',
}
SETTINGS = {
    'A': '''
# v4: multiplier of the approach potential 0.5*exp(-25d^2)+0.5*exp(-d^2). 1 reproduces v3.
APPROACH_POTENTIAL_SCALE = 10.
''',
    'B': '''
# v4: the per-step approach_velocity term is replaced by the potential difference of
# -APPROACH_RING_POTENTIAL*min(gripper-guide distance, 0.25 m). 20: +5 from 0.25 m to the object.
APPROACH_RING_POTENTIAL = 20.
''',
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
    patch(1, f"TASK_MODE = '{task}_I_AUTO_V3'\n", f"TASK_MODE = '{task}_I_AUTO_V4'\n")
    put(1, get(1) + SETTINGS[task])
    patch(4, "        version3=mode.endswith('_AUTO_V3')\n        version2=mode.endswith(('_AUTO_V2','_AUTO_V3'))\n"
             "        mode=mode.removesuffix('_V2').removesuffix('_V3')\n",
          "        version4=mode.endswith('_AUTO_V4')\n"
          "        version3=mode.endswith(('_AUTO_V3','_AUTO_V4'))\n        version2=mode.endswith(('_AUTO_V2','_AUTO_V3','_AUTO_V4'))\n"
          "        mode=mode.removesuffix('_V2').removesuffix('_V3').removesuffix('_V4')\n")
    patch(4, "        self.auto_v3=version3\n",
          "        self.auto_v3=version3\n"
          "        self.auto_v4=version4\n"
          "        # v4 weights (A: approach potential scale, B: ring potential); v3 values when not v4.\n"
          "        self.approach_potential_scale=float(globals().get('APPROACH_POTENTIAL_SCALE',10.)) if version4 else 1.\n"
          "        self.approach_ring_potential=float(globals().get('APPROACH_RING_POTENTIAL',20.)) if version4 else 0.\n"
          "        if not (self.approach_potential_scale>0 and self.approach_ring_potential>=0):\n"
          "            raise ValueError('APPROACH_POTENTIAL_SCALE must be > 0 and APPROACH_RING_POTENTIAL >= 0')\n")
    if task == 'A':
        patch(4, "            return torch.stack((approach,w['detection']*self.detected.to(d.dtype)),-1)\n",
              "            if getattr(self,'auto_v4',False):\n"
              "                approach=self.approach_potential_scale*approach\n"
              "            return torch.stack((approach,w['detection']*self.detected.to(d.dtype)),-1)\n")
    else:
        patch(4, "            return torch.stack((w['radius']*radius-w['base_speed']*gd/c.dt,grip),-1)\n",
              "            first=w['radius']*radius-w['base_speed']*gd/c.dt\n"
              "            if getattr(self,'auto_v4',False):\n"
              "                # v4: replaces the per-step approach_velocity term inside 0.25 m.\n"
              "                first=first-self.approach_ring_potential*gd.clamp_max(.25)\n"
              "            return torch.stack((first,grip),-1)\n")
        patch(4, "                   torch.where(gd<=.25,w['approach_velocity']*velocity.clamp_max(3.).exp(),0.)+w['hold']*self.hold+w['held']*held,\n",
              "                   (0. if getattr(self,'auto_v4',False) else torch.where(gd<=.25,w['approach_velocity']*velocity.clamp_max(3.).exp(),0.))\n"
              "                   +w['hold']*self.hold+w['held']*held,\n")
    # The v3 fixtures keep testing the v3 mode (TASK_MODE is now v4).
    patch(7, "    env=make_batch(2,device,TASK_MODE,SEED)\n    assert env.auto_v2 and env.auto_v3\n",
          "    env=make_batch(2,device,TASK_MODE.replace('_V4','_V3'),SEED)\n    assert env.auto_v2 and env.auto_v3\n")
    put(7, get(7) + '\n\n' + (HERE / 'validate_auto_v4.py').read_text())
    patch(8, "    report['auto_v3']=validate_auto_v3(DEVICE)\n",
          "    report['auto_v3']=validate_auto_v3(DEVICE)\n    report['auto_v4']=validate_auto_v4(DEVICE)\n")
    (ROOT / target).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return ROOT / target


if __name__ == '__main__':
    for task in sys.argv[1:] or TARGETS:
        print(build(task))

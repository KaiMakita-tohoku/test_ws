"""Generate A-I-Auto-v2 / B-I-Auto-v2 from the A-I-Auto / B-I-Auto patches.

Changes against v1 (user instruction 2026-12-18, items 1-3), all gated by TASK_MODE '*_I_AUTO_V2':
 1. Automatic closure is triggered by an IR break-beam sensor across the finger gap, placed
    IR_BEAM_FROM_TIP (settings cell, default 0.045 m) behind the fingertips, instead of the
    front-entry audit. Before capture the fingers reopen once the beam is clear.
 2. Closing fingers stop at the object's width whenever it overlaps the finger span;
    they no longer close through a partly inserted object.
 3. Reward terms that pay every step without progress become potential differences
    Phi(s')-Phi(s) (episode sum telescopes, holding still pays 0):
      A: approach (approach_near/far of the gripper-object distance) and detection.
      B: radius + base distance to the pre-grasp point (replaces the base-speed magnitude,
         scale base_speed/dt), and the gripper-shape term.
    Weights, the other terms, observations, actions, PPO and the rest of the physics are unchanged.
Existing Notebooks are only read.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('ab_auto_build', ROOT / 'paper_reproduction_ab_auto' / 'build.py')
auto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auto)
fast, patched_sources, replace_once = auto.fast, auto.patched_sources, auto.replace_once

TARGETS = {
    'A': ('reproduction_A_jung_inequality_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v2_fast_gpu.ipynb', 'A-I-Auto-v2 — jung'),
    'B': ('reproduction_B_fastgrasp_inequality_gpu.ipynb', 'reproduction_B_fastgrasp_inequality_auto_v2_fast_gpu.ipynb', 'B-I-Auto-v2 — fastgrasp'),
}

INTRO = '''# {title} — 指間への完全進入で自動閉鎖・ポテンシャル型報酬・CUDA Graph

`{source}` を元にした A-I-Auto / B-I-Auto の改良系列です（生成元 `paper_reproduction_ab_auto_v2/build.py`）。v1との違いは次の3点です。
1. 自動閉鎖は、指の間を横切るIRブレークビームセンサ（片方の指から発光し、反対側の指で遮断を検出）で始めます。光線の位置は指先からの距離 `IR_BEAM_FROM_TIP`（設定セル、既定0.045 m）です。v1は物体の前縁が指先を越えた時点でした。捕捉前に遮断が解けると、同じ速度で開きます。
2. 物体が指の範囲に掛かっている間、指は物体の幅より狭く閉じません。
3. 何もしなくても毎ステップ得られた報酬項を、ポテンシャル差 Φ(s')−Φ(s) に変えました。その場に留まると0で、1話の合計は Φ(終了)−Φ(開始) になります。{note}

重み、その他の報酬項、観測、行動（5成分）、PPO、上記以外の物理は v1 と同じです。論文の報酬から外れるため、再現実験ではなく改良版として扱います。
'''
NOTES = {'A': ' Aの対象は接近項（approach_near・far）と検出項（detection）です。',
         'B': ' Bの対象は radius と車体の把持前位置までの距離（base_speed/dt を係数にして、速さの大きさの代わりに使う）、およびグリッパ形状項です。'}

V2_ENV_EDITS = [
    ("        automatic=mode.endswith('_AUTO')\n        mode=mode.removesuffix('_AUTO').removesuffix('_I')\n",
     "        version2=mode.endswith('_AUTO_V2')\n        mode=mode.removesuffix('_V2')\n"
     "        automatic=mode.endswith('_AUTO')\n        mode=mode.removesuffix('_AUTO').removesuffix('_I')\n"),
    ("        self.automatic_gripper=automatic\n",
     "        self.automatic_gripper=automatic\n        self.auto_v2=version2\n"
     "        self.closing_prev=z.bool()\n        self.ir_broken=z.bool()\n        self.shaping_phi=z[:,None].expand(-1,2).clone()\n"
     "        # IR beam distance behind the fingertips (m); IR_BEAM_FROM_TIP in the settings cell.\n"
     "        self.ir_beam_from_tip=float(globals().get('IR_BEAM_FROM_TIP',.045))\n"
     "        if not 0<self.ir_beam_from_tip<=config.finger_length:\n"
     "            raise ValueError(f'IR_BEAM_FROM_TIP must be in (0, {config.finger_length}]')\n"),
    ("        automatic=getattr(self,'automatic_gripper',False)\n        if automatic:\n",
     "        automatic=getattr(self,'automatic_gripper',False)\n        v2=getattr(self,'auto_v2',False)\n        if automatic:\n"),
    ("""            if automatic:
                # Start only after the swept front-entry audit accepts entry.
                # Leaving the cavity reopens the fingers at the existing rate.
                closing=self.entry
                started=can_pinch&~penetration&~overflow&~outside&closing&~was_entered
                closure_starts+=started.long()
            delta=c.opening*h/c.close_seconds
            updated=torch.where(closing,torch.minimum(self.opening,torch.maximum(
                torch.where(valid,width,0.),self.opening-delta)),(self.opening+delta).clamp_max(c.opening))
""", """            if automatic and v2:
                # v2: IR break-beam sensor. The beam runs across the gap from one finger to the
                # other at ir_beam_from_tip behind the fingertips; closing starts when the object
                # outline cuts it and, before capture, the fingers reopen once it is clear.
                beam_x=self.sweep.tip-self.ir_beam_from_tip
                half=self.opening/2
                beam=boxes(torch.stack((torch.full_like(half,beam_x-1e-9),-half),-1),
                           torch.stack((torch.full_like(half,beam_x+1e-9),half),-1))
                self.ir_broken=torch.where(can_pinch,polygons_overlap(outline,beam)&(self.opening>0),self.ir_broken)
                closing=self.ir_broken
                started=can_pinch&~penetration&~overflow&~outside&closing&~self.closing_prev
                closure_starts+=started.long()
                self.closing_prev=torch.where(can_pinch&~penetration&~overflow,closing,self.closing_prev)
            elif automatic:
                # Start only after the swept front-entry audit accepts entry.
                # Leaving the cavity reopens the fingers at the existing rate.
                closing=self.entry
                started=can_pinch&~penetration&~overflow&~outside&closing&~was_entered
                closure_starts+=started.long()
            delta=c.opening*h/c.close_seconds
            if v2:
                # v2: closing fingers stop at the object while it overlaps the finger span.
                span=(outline[...,0].amax(-1)>=-self.sweep.tip)&(outline[...,0].amin(-1)<=self.sweep.tip)
                floor=torch.where(valid|span,width,0.)
            else:
                floor=torch.where(valid,width,0.)
            updated=torch.where(closing,torch.minimum(self.opening,torch.maximum(
                floor,self.opening-delta)),(self.opening+delta).clamp_max(c.opening))
"""),
    # Potential-based shaping (v2).
    ("        unsafe=(current>=1)&(current<=3)\n        terms=(*terms[:-1],",
     """        if getattr(self,'auto_v2',False):
            phi=self.shaping_potential()
            shaped=phi-self.shaping_phi
            self.shaping_phi=phi
            if self.paper=='A':
                terms=(shaped[:,0],shaped[:,1],*terms[2:])
            else:
                terms=(shaped[:,0],terms[1],terms[2],shaped[:,1],*terms[4:])
        unsafe=(current>=1)&(current<=3)
        terms=(*terms[:-1],"""),
    ("    def support(self):\n",
     """    def shaping_potential(self):
        # v2: Phi of the per-step terms that paid without progress; reward is Phi(s')-Phi(s).
        w=self.reward_weights
        c=self.c
        tool,ee,yaw,rel=self.kinematics()
        if self.paper=='A':
            d=rel.norm(dim=-1)
            approach=w['approach_near']*torch.exp(-25*d.square())+w['approach_far']*torch.exp(-d.square())
            return torch.stack((approach,w['detection']*self.detected.to(d.dtype)),-1)
        base=self.drive.pose
        radius=tool[:,:2].norm(dim=-1)
        goal=self.guide[:,:2]-torch.stack((torch.zeros_like(radius),radius),-1)-base[:,:2]
        gd=(ee-self.guide[:,:2]).norm(dim=-1)
        hand=1-self.opening/c.opening
        target=1-self.guide[:,3]/c.opening
        grip=torch.where(gd>.2,w['gripper_far']/(1+2*hand.abs()),w['gripper_near']/(1+2*(hand-target).abs()))
        return torch.stack((w['radius']*radius-w['base_speed']*goal.norm(dim=-1)/c.dt,grip),-1)

    def support(self):
"""),
    ("        for name in ('stage','hold','released','detected','previous','history','stage_seen','automatic_closure_count',\n",
     "        for name in ('stage','hold','released','detected','previous','history','stage_seen','automatic_closure_count','closing_prev','ir_broken',\n"),
    ("            self.reason=torch.where(mask&~feasible.any(-1),9,self.reason)\n",
     "            self.reason=torch.where(mask&~feasible.any(-1),9,self.reason)\n"
     "        if getattr(self,'auto_v2',False):\n"
     "            self.shaping_phi=torch.where(mask[:,None],self.shaping_potential(),self.shaping_phi)\n"),
    ("        self.reward_weights=resolve_reward_weights(self.paper,overrides)\n        return self.reward_weights\n",
     "        self.reward_weights=resolve_reward_weights(self.paper,overrides)\n"
     "        if getattr(self,'auto_v2',False):\n            self.shaping_phi=self.shaping_potential()\n"
     "        return self.reward_weights\n"),
]

V2_WORKFLOW_EDITS = [
    # Checkpoints and graph restores carry the v2 state.
    ("'detected','automatic_closure_count',\n", "'detected','automatic_closure_count','closing_prev','ir_broken','shaping_phi',\n"),
]

V2_MAIN_EDITS = [
    ("    report['auto_gripper']=validate_auto_gripper(DEVICE)\n",
     "    report['auto_gripper_v2']=validate_auto_v2(DEVICE)\n"),
]


def build(task):
    source_name, target_name, title = TARGETS[task]
    notebook = json.loads((ROOT / source_name).read_text())
    cells = notebook['cells']
    texts = patched_sources([''.join(c['source']) for c in cells])
    texts[0] = INTRO.format(title=title, source=source_name, note=NOTES[task])
    texts[1] = (auto.set_settings(texts[1], f'{task}_I_AUTO_V2').rstrip('\n') + '\n' + fast.SETTINGS.rstrip('\n')
                + '\n\n# IR break-beam sensor: distance of the beam behind the fingertips (m), 0 < d <= 0.07.\n'
                + '# The fingers start closing when the object cuts the beam. 0.045: a square 0.04 m object\n'
                + '# entering straight is wholly between the fingers when the beam breaks.\n'
                + 'IR_BEAM_FROM_TIP = 0.045\n')
    for old, new in auto.ENV_EDITS + V2_ENV_EDITS:
        texts[4] = replace_once(texts[4], old, new, 'cell 4')
    for old, new in fast.TRAINING_EDITS + auto.WORKFLOW_EDITS + V2_WORKFLOW_EDITS:
        texts[5] = replace_once(texts[5], old, new, 'cell 5')
    for old, new in auto.VALIDATION_EDITS:
        texts[7] = replace_once(texts[7], old, new, 'cell 7')
    texts[7] = (texts[7].rstrip('\n') + '\n\n' + (auto.FAST / 'notebook_validation.py').read_text()
                + '\n\n' + (HERE / 'validate_auto_v2.py').read_text())
    for old, new in fast.MAIN_EDITS + auto.MAIN_EDITS + V2_MAIN_EDITS:
        texts[8] = replace_once(texts[8], old, new, 'cell 8')
    for cell, text in zip(cells, texts):
        lines = text.split('\n')
        cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
        if cell['cell_type'] == 'code':
            compile(text, cell.get('id', 'cell'), 'exec')
            cell.update(execution_count=None, outputs=[])
    if notebook.get('nbformat_minor', 0) >= 5:
        for index, cell in enumerate(cells):
            cell.setdefault('id', f'cell-{index}')
    target = ROOT / target_name
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
    return target


if __name__ == '__main__':
    for task in sys.argv[1:] or TARGETS:
        print(build(task))

"""Build C-IR-Auto-Forward-v2 from the v3.4 Notebook (kept unchanged).

Same changes as A/B-I-Auto-v2 items 1 and 2:
  1. the automatic closure starts when the object cuts an IR break-beam across the finger gap,
     IR_BEAM_FROM_TIP behind the fingertips, and reopens when the beam clears before capture;
  2. while the object lies between the fingers they stop at its width instead of closing through it.
Item 3 (potential-based rewards) has no counterpart: C pays no positive per-step term before the
grasp (distance and control are penalties, the retreat shaping is already a potential difference).
"""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v3_4_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_v2_gpu.ipynb'

TITLE='''# C-IR-Auto-Forward-v2｜IRブレークビームによる自動閉鎖

v3.4（`reproduction_C_inequality_retreat_auto_forward_fast_v3_4_gpu.ipynb`）を元にした改良系列です（生成元 `paper_reproduction_forward_auto_v2/build.py`）。
1. 自動閉鎖の開始は、指の間を横切るIRブレークビームの遮断です。位置は設定セルの `IR_BEAM_FROM_TIP`（指先からの距離 m）。把持前に遮断が解けると開きます。
2. 物体が指の間にある間、指は物体の幅で止まり、物体を突き抜けて閉じません。

報酬・観測・行動・成功条件・PPOはv3.4と同じです。学習は既定で無効。
'''


def build():
    notebook=json.loads(SOURCE.read_text())
    cells=notebook['cells']
    def get(i):
        return ''.join(cells[i]['source'])
    def put(i,text):
        if cells[i]['cell_type']=='code':
            compile(text,f'cell {i}','exec')
            cells[i].update(execution_count=None,outputs=[])
        cells[i]['source']=text.splitlines(keepends=True)
    def patch(i,old,new,count=1):
        text=get(i)
        if text.count(old)!=count:
            raise ValueError((i,old,text.count(old)))
        put(i,text.replace(old,new))

    put(0,TITLE)
    patch(1,"TASK_MODE = 'C_IR_AUTO_FORWARD'\n","TASK_MODE = 'C_IR_AUTO_FORWARD_V2'\n")
    patch(1,"ARM_REPLAY_PATH = None  # auto-detect the preserved 64-lane v3.3 failure fixture\n",
          """ARM_REPLAY_PATH = None  # v3.4 arm fixture replay is skipped in this series (other task mode)

# IR break-beam sensor: distance of the beam behind the fingertips (m), 0 < d <= 0.07.
# The fingers start closing when the object cuts the beam. 0.045: a square 0.04 m object
# entering straight is wholly between the fingers when the beam breaks.
IR_BEAM_FROM_TIP = 0.045
""")

    # Task mode: the v2 mode keeps every C_IR_AUTO_FORWARD branch; checkpoints record the full mode.
    patch(4,"        if mode != 'C_IR_AUTO_FORWARD':",
          "        if mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2'):")
    patch(4,"self.mode=='C_IR_AUTO_FORWARD'","self.mode.startswith('C_IR_AUTO_FORWARD')",count=5)
    patch(5,"mode=='C_IR_AUTO_FORWARD'","mode.startswith('C_IR_AUTO_FORWARD')",count=3)
    patch(4,"        self.automatic_closure_count=z.long()\n",
          """        self.automatic_closure_count=z.long()
        self.auto_v2=mode.endswith('_V2')
        self.closing_prev=z.bool()
        self.ir_broken=z.bool()
        self.ir_beam_from_tip=float(globals().get('IR_BEAM_FROM_TIP',.045))
        if not 0<self.ir_beam_from_tip<=config.finger_length:
            raise ValueError(f'IR_BEAM_FROM_TIP must be in (0, {config.finger_length}]')
""")
    patch(4,"'departing','grasped','normal_grasp','phase','automatic_closure_count'):",
          "'departing','grasped','normal_grasp','phase','automatic_closure_count',\n"
          "                     'closing_prev','ir_broken'):")
    patch(4,"""            # Start only after the shared swept front-entry audit accepts entry.
            # Leaving the cavity reopens the fingers at the existing rate.
            closing=self.entry
            started=can_pinch&~penetration&~overflow&~outside&closing&~was_entered
            closure_starts+=started.long()
            delta=c.opening*h/c.close_seconds
            updated=torch.where(closing,torch.minimum(self.opening,torch.maximum(
                torch.where(valid,width,0.),self.opening-delta)),(self.opening+delta).clamp_max(c.opening))""",
          """            if self.auto_v2:
                # IR break-beam across the gap, ir_beam_from_tip behind the fingertips: the
                # fingers close while the object cuts it and reopen if it clears before capture.
                beam_x=self.sweep.tip-self.ir_beam_from_tip
                half=self.opening/2
                beam=boxes(torch.stack((torch.full_like(half,beam_x-1e-9),-half),-1),
                           torch.stack((torch.full_like(half,beam_x+1e-9),half),-1))
                self.ir_broken=torch.where(can_pinch,polygons_overlap(outline,beam)&(self.opening>0),self.ir_broken)
                closing=self.ir_broken
                started=can_pinch&~penetration&~overflow&~outside&closing&~self.closing_prev
                self.closing_prev=torch.where(can_pinch&~penetration&~overflow,closing,self.closing_prev)
                # While the object lies between the fingers they stop at its width.
                span=(outline[...,0].amax(-1)>=-self.sweep.tip)&(outline[...,0].amin(-1)<=self.sweep.tip)
                floor=torch.where(valid|span,width,0.)
            else:
                # Start only after the shared swept front-entry audit accepts entry.
                # Leaving the cavity reopens the fingers at the existing rate.
                closing=self.entry
                started=can_pinch&~penetration&~overflow&~outside&closing&~was_entered
                floor=torch.where(valid,width,0.)
            closure_starts+=started.long()
            delta=c.opening*h/c.close_seconds
            updated=torch.where(closing,torch.minimum(self.opening,torch.maximum(
                floor,self.opening-delta)),(self.opening+delta).clamp_max(c.opening))""")
    # Checkpoints, graph state slots and the backend comparisons carry the beam state.
    patch(5,"'entry','departing','grasped','normal_grasp','phase','automatic_closure_count')",
          "'entry','departing','grasped','normal_grasp','phase','automatic_closure_count',\n"
          "            'closing_prev','ir_broken')")

    # The v1 gripper fixtures in validate() test the entry rule: run them in v1 mode.
    patch(7,"""    env=make_batch(1,device,TASK_MODE,SEED)
    action=env.tensor([[-1.,0.,0.,0.]])""","""    v1_mode='C_IR_AUTO_FORWARD'  # entry-rule fixtures; the v2 rules: validate_auto_v2
    env=make_batch(1,device,v1_mode,SEED)
    action=env.tensor([[-1.,0.,0.,0.]])""")
    patch(7,"    front=make_batch(1,device,TASK_MODE,SEED)","    front=make_batch(1,device,v1_mode,SEED)")
    patch(7,"    escaped=make_batch(1,device,TASK_MODE,SEED)","    escaped=make_batch(1,device,v1_mode,SEED)")
    put(7,get(7)+'\n\n'+(HERE/'validate_auto_v2.py').read_text())

    patch(8,"report['cuda_validation']=dict(drive=validate_forward(DEVICE),task=validate(DEVICE))",
          "report['cuda_validation']=dict(drive=validate_forward(DEVICE),task=validate(DEVICE),\n"
          "                                     auto_v2=validate_auto_v2(DEVICE))")
    patch(8,"    report['cpu_validation']=validate_forward('cpu')",
          "    report['cpu_validation']=dict(drive=validate_forward('cpu'),auto_v2=validate_auto_v2('cpu'))")
    patch(8,"Path('forward_v3_4_validation')","Path('forward_auto_v2_validation')")
    patch(8,"""        case=Path(ARM_REPLAY_PATH) if ARM_REPLAY_PATH else locate_arm_case()
        if case is None or not case.is_file():
            report['arm_prefix']='Saved fixture not found; set ARM_REPLAY_PATH to run its replay'
        else:
            report['arm_prefix']=replay_arm_case(case,DEVICE,VALIDATION_LOG_DIR)""",
          """        # The arm is unchanged from v3.4; its saved v3.3 fixture belongs to the v1 task mode.
        report['arm_prefix']='skipped: v3.4 fixture (C_IR_AUTO_FORWARD); verified by the v3.4 Notebook'""")
    patch(8,"'v3_4_validation',exc)","'auto_v2_validation',exc)")
    patch(8,"_v3_4_{datetime.now()","_v2_{datetime.now()")
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())

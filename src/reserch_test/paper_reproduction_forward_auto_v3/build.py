"""Build C-IR-Auto-Forward-v3 from the v2 Notebook (kept unchanged).

Change against v2 (user instruction 2026-12-18, improvement 3 after the v2 run): the per-step
pre-grasp penalty -|gripper-object distance| becomes the potential difference Phi(s')-Phi(s) with
Phi=-distance (undiscounted; at termination the actual final state's Phi). The episode sum is
Phi(end)-Phi(reset), so ending the episode early no longer saves penalty. In v1-v2 nearly every
episode ended in a collision or penetration within ~20 steps. Weights, other terms, IR closure,
observations, actions, success, PPO and the arm are unchanged.
"""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_v2_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_v3_gpu.ipynb'

TITLE='''# C-IR-Auto-Forward-v3｜距離報酬のポテンシャル化

v2（`reproduction_C_inequality_retreat_auto_forward_v2_gpu.ipynb`）を元にした改良系列です（生成元 `paper_reproduction_forward_auto_v3/build.py`）。
- 把持前の毎ステップの罰「−手先と物体の距離」を、ポテンシャル差 Φ(s')−Φ(s)（Φ=−距離）に替えました。1話の合計は Φ(終了)−Φ(開始) になり、早く終わっても罰が減りません。v1・v2では、ほぼ全話が約20ステップで衝突か貫通で終わりました。

IRブレークビームによる自動閉鎖（`IR_BEAM_FROM_TIP`）、指が物体の幅で止まる処理、その他の報酬・観測・行動・成功条件・PPO・アームは v2 と同じです。学習は既定で無効。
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
    patch(1,"TASK_MODE = 'C_IR_AUTO_FORWARD_V2'\n","TASK_MODE = 'C_IR_AUTO_FORWARD_V3'\n")
    patch(4,"        if mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2'):",
          "        if mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2','C_IR_AUTO_FORWARD_V3'):")
    patch(4,"        self.auto_v2=mode.endswith('_V2')\n",
          "        self.auto_v2=mode.endswith(('_V2','_V3'))\n"
          "        self.auto_v3=mode.endswith('_V3')\n"
          "        self.approach_phi=z.clone()  # v3: Phi=-|gripper-object distance| of the last step\n")
    patch(4,"        self.opening=torch.where(mask,c.opening,self.opening)\n        self.reason=torch.where(mask,torch.where(valid.any(-1),0,9),self.reason)\n",
          """        self.opening=torch.where(mask,c.opening,self.opening)
        self.reason=torch.where(mask,torch.where(valid.any(-1),0,9),self.reason)
        if self.auto_v3:
            _,_,_,start=self.kinematics()
            self.approach_phi=torch.where(mask,-start.norm(dim=-1),self.approach_phi)
""")
    patch(4,"        distance=torch.where(was_phase,0.,-relative.norm(dim=-1))\n",
          """        distance=torch.where(was_phase,0.,-relative.norm(dim=-1))
        if self.auto_v3:
            # Potential difference: the episode sum is Phi(end)-Phi(reset); stopping pays 0.
            phi=-relative.norm(dim=-1)
            distance=torch.where(was_phase,0.,phi-self.approach_phi)
            self.approach_phi=phi
""")
    patch(5,"            'closing_prev','ir_broken')","            'closing_prev','ir_broken','approach_phi')")
    put(7,get(7)+'\n\n'+(HERE/'validate_auto_v3.py').read_text())
    patch(8,"                                     auto_v2=validate_auto_v2(DEVICE))",
          "                                     auto_v2=validate_auto_v2(DEVICE),auto_v3=validate_auto_v3(DEVICE))")
    patch(8,"auto_v2=validate_auto_v2('cpu'))","auto_v2=validate_auto_v2('cpu'),auto_v3=validate_auto_v3('cpu'))")
    patch(8,"Path('forward_auto_v2_validation')","Path('forward_auto_v3_validation')")
    patch(8,"'auto_v2_validation',exc)","'auto_v3_validation',exc)")
    patch(8,"_v2_{datetime.now()","_v3_{datetime.now()")
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())

"""Build C-IR-Auto-Forward-v4 from the v3 Notebook (kept unchanged).

Change against v3 (user instruction 2026-12-19, after the v3 run): the pre-grasp distance term
keeps v3's potential difference Phi(s')-Phi(s) (Phi=-distance) and adds back v2's per-step
penalty with a small weight: -STEP_DISTANCE_WEIGHT*|gripper-object distance| (default 0.03).
v2 (weight 1) ended episodes early in collisions; v3 (weight 0) waited ~0.6 m from the object
until timeout. With 0.03 the penalty of a whole 150-step episode stays below the collision
penalty (10) for distances below 2.2 m. Weights, other terms, IR closure, observations, actions,
success, PPO and the arm are unchanged.
"""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_v3_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_v4_gpu.ipynb'

TITLE='''# C-IR-Auto-Forward-v4｜ポテンシャル差＋小さな毎ステップ距離罰

v3（`reproduction_C_inequality_retreat_auto_forward_v3_gpu.ipynb`）を元にした改良系列です（生成元 `paper_reproduction_forward_auto_v4/build.py`）。
- 把持前の距離項は、v3のポテンシャル差 Φ(s')−Φ(s)（Φ=−距離）に、毎ステップの罰 −`STEP_DISTANCE_WEIGHT`×距離（既定 0.03）を加えたものです。
- v2（重み1）は早く衝突して終える方策に、v3（重み0）は物体の約0.6 m手前でタイムアウトまで待つ方策になりました。0.03なら150ステップの罰の合計は、距離2.2 m未満で衝突の罰10より小さくなります。

IRブレークビームによる自動閉鎖（`IR_BEAM_FROM_TIP`）、指が物体の幅で止まる処理、その他の報酬・観測・行動・成功条件・PPO・アームは v3 と同じです。学習は既定で無効。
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
    patch(1,"TASK_MODE = 'C_IR_AUTO_FORWARD_V3'\n","TASK_MODE = 'C_IR_AUTO_FORWARD_V4'\n")
    patch(1,"IR_BEAM_FROM_TIP = 0.045",
          "IR_BEAM_FROM_TIP = 0.045\n\n"
          "# v4: weight of the per-step pre-grasp penalty -w*|gripper-object distance|, added to the\n"
          "# potential difference of v3. 0 reproduces v3; v2 used 1 without the potential.\n"
          "STEP_DISTANCE_WEIGHT = 0.03")
    patch(4,"        if mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2','C_IR_AUTO_FORWARD_V3'):",
          "        if mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2','C_IR_AUTO_FORWARD_V3',\n"
          "                        'C_IR_AUTO_FORWARD_V4'):")
    patch(4,"        self.auto_v2=mode.endswith(('_V2','_V3'))\n        self.auto_v3=mode.endswith('_V3')\n",
          "        self.auto_v2=mode.endswith(('_V2','_V3','_V4'))\n"
          "        self.auto_v3=mode.endswith(('_V3','_V4'))\n"
          "        self.auto_v4=mode.endswith('_V4')\n"
          "        self.step_distance_weight=float(globals().get('STEP_DISTANCE_WEIGHT',.03)) if self.auto_v4 else 0.\n"
          "        if not 0<=self.step_distance_weight<=1:\n"
          "            raise ValueError('STEP_DISTANCE_WEIGHT must be in [0, 1]')\n")
    patch(4,"            distance=torch.where(was_phase,0.,phi-self.approach_phi)\n",
          "            distance=torch.where(was_phase,0.,phi-self.approach_phi)\n"
          "            if self.auto_v4:\n"
          "                # Small per-step pressure toward the object; phi=-distance.\n"
          "                distance=distance+torch.where(was_phase,0.,self.step_distance_weight*phi)\n")
    # The v3 fixtures keep testing the v3 mode (TASK_MODE is now v4).
    patch(7,"    env=make_batch(8,device,TASK_MODE,SEED)\n    assert env.auto_v2 and env.auto_v3\n",
          "    env=make_batch(8,device,'C_IR_AUTO_FORWARD_V3',SEED)\n    assert env.auto_v2 and env.auto_v3\n")
    patch(7,"    still=make_batch(1,device,TASK_MODE,SEED)\n","    still=make_batch(1,device,'C_IR_AUTO_FORWARD_V3',SEED)\n")
    put(7,get(7)+'\n\n'+(HERE/'validate_auto_v4.py').read_text())
    patch(8,"auto_v3=validate_auto_v3(DEVICE))",
          "auto_v3=validate_auto_v3(DEVICE),auto_v4=validate_auto_v4(DEVICE))")
    patch(8,"auto_v3=validate_auto_v3('cpu'))","auto_v3=validate_auto_v3('cpu'),auto_v4=validate_auto_v4('cpu'))")
    patch(8,"Path('forward_auto_v3_validation')","Path('forward_auto_v4_validation')")
    patch(8,"'auto_v3_validation',exc)","'auto_v4_validation',exc)")
    patch(8,"_v3_{datetime.now()","_v4_{datetime.now()")
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())

"""Build C-IR-Auto-Forward-v5 from the v4 Notebook (kept unchanged).

Change against v4 at STEP_DISTANCE_WEIGHT 0.3 (user instruction 2026-12-19, after the
penetration study): the approach potential Phi=-distance gains an alignment term near the object,
    Phi = -d - ALIGN_WEIGHT * clamp(1 - d/ALIGN_RADIUS, 0, 1) * m,
    m = |y| + (sx/2 |sin t| + sy/2 |cos t|) - min(sx, sy)/2,
where y is the object's lateral offset in the gripper frame and t the object's yaw relative to the
gripper. m is how far the object's extent reaches sideways beyond a centred, aligned object: the
open fingers (0.09 m) accept it while m stays below (0.09 - 0.04)/2. With weight 0.3, 66 of 100
replayed episodes ended in finger penetration with the fingers open, lateral offset median 0.057 m
(41 of 66 above 0.045 m), yaw difference median 0.48 rad. The per-step penalty keeps v4's
-STEP_DISTANCE_WEIGHT*distance (distance only). Observations, actions, IR closure, success, PPO
and the arm are unchanged; the quantities used are already in the observation.
"""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_v4_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_v5_gpu.ipynb'

TITLE='''# C-IR-Auto-Forward-v5｜接近ポテンシャルに横ずれと向きを追加

v4（`reproduction_C_inequality_retreat_auto_forward_v4_gpu.ipynb`）を元にした改良系列です（生成元 `paper_reproduction_forward_auto_v5/build.py`）。
- 接近のポテンシャル Φ=−距離 に、物体の近く（`ALIGN_RADIUS`、既定0.3 m以内）でだけ効く項を足しました。Φ=−d−`ALIGN_WEIGHT`×clamp(1−d/`ALIGN_RADIUS`,0,1)×m。
- m＝|横ずれ|＋（物体がグリッパの横方向に占める半幅）−（物体の短辺の半分）。物体が指の正面にあり向きもそろっていれば0で、ずれるほど大きくなります。全開の指（0.09 m）に入るのは m が (0.09−0.04)/2＝0.025 m 未満のときです。
- v4（重み0.3）では、再生100話のうち66話が指を全開にしたまま指が物体に当たって終わりました。横ずれの中央値は0.057 m、向きの差の中央値は0.48 radでした。
- 毎ステップの罰は v4 と同じ −`STEP_DISTANCE_WEIGHT`×距離（既定 0.3、距離だけ）です。

IRブレークビームによる自動閉鎖、観測・行動・成功条件・PPO・アームは v4 と同じです。使う量（グリッパ座標の物体位置と相対的な向き）はすでに観測に含まれています。学習は既定で無効。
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
    patch(1,"TASK_MODE = 'C_IR_AUTO_FORWARD_V4'\n","TASK_MODE = 'C_IR_AUTO_FORWARD_V5'\n")
    patch(1,"STEP_DISTANCE_WEIGHT = 0.03",
          "STEP_DISTANCE_WEIGHT = 0.3   # v5 compares against v4 at 0.3 (v4 default 0.03)\n\n"
          "# v5: alignment term of the approach potential near the object (see the title cell).\n"
          "ALIGN_WEIGHT = 1.0   # >= 0; 0 reproduces v4\n"
          "ALIGN_RADIUS = 0.3   # m, > 0")
    patch(4,"                        'C_IR_AUTO_FORWARD_V4'):","                        'C_IR_AUTO_FORWARD_V4','C_IR_AUTO_FORWARD_V5'):")
    patch(4,"        self.auto_v2=mode.endswith(('_V2','_V3','_V4'))\n"
            "        self.auto_v3=mode.endswith(('_V3','_V4'))\n"
            "        self.auto_v4=mode.endswith('_V4')\n",
          "        self.auto_v2=mode.endswith(('_V2','_V3','_V4','_V5'))\n"
          "        self.auto_v3=mode.endswith(('_V3','_V4','_V5'))\n"
          "        self.auto_v4=mode.endswith(('_V4','_V5'))\n"
          "        self.auto_v5=mode.endswith('_V5')\n"
          "        self.align_weight=float(globals().get('ALIGN_WEIGHT',1.)) if self.auto_v5 else 0.\n"
          "        self.align_radius=float(globals().get('ALIGN_RADIUS',.3))\n"
          "        if not (self.align_weight>=0 and self.align_radius>0):\n"
          "            raise ValueError('ALIGN_WEIGHT must be >= 0 and ALIGN_RADIUS > 0')\n")
    patch(4,"    def reset_candidates(self,noise):\n",
          "    def alignment_misfit(self,relative):\n"
          "        # v5: sideways reach of the object beyond a centred, aligned one (gripper frame).\n"
          "        _,_,yaw,_=self.kinematics()\n"
          "        # Python floats (no host-to-device copy inside the captured step).\n"
          "        sx,sy=(float(v) for v in self.c.object_size[:2])\n"
          "        t=self.object_pose[:,2]-yaw\n"
          "        extent=sx/2*t.sin().abs()+sy/2*t.cos().abs()\n"
          "        return relative[:,1].abs()+extent-min(sx,sy)/2\n\n"
          "    def approach_potential(self,relative):\n"
          "        d=relative.norm(dim=-1)\n"
          "        if not self.auto_v5:\n"
          "            return -d\n"
          "        gate=(1-d/self.align_radius).clamp(0.,1.)\n"
          "        return -d-self.align_weight*gate*self.alignment_misfit(relative)\n\n"
          "    def reset_candidates(self,noise):\n")
    patch(4,"            self.approach_phi=torch.where(mask,-start.norm(dim=-1),self.approach_phi)\n",
          "            self.approach_phi=torch.where(mask,self.approach_potential(start),self.approach_phi)\n")
    patch(4,"            phi=-relative.norm(dim=-1)\n"
            "            distance=torch.where(was_phase,0.,phi-self.approach_phi)\n"
            "            if self.auto_v4:\n"
            "                # Small per-step pressure toward the object; phi=-distance.\n"
            "                distance=distance+torch.where(was_phase,0.,self.step_distance_weight*phi)\n",
          "            phi=self.approach_potential(relative)\n"
          "            distance=torch.where(was_phase,0.,phi-self.approach_phi)\n"
          "            if self.auto_v4:\n"
          "                # Small per-step pressure toward the object (distance only, also in v5).\n"
          "                distance=distance-torch.where(was_phase,0.,self.step_distance_weight*relative.norm(dim=-1))\n")
    # The v4 fixtures keep testing v4 at its own default weight 0.03 (this Notebook sets 0.3).
    patch(7,"def validate_auto_v4(device):\n","def _validate_auto_v4(device):\n")
    put(7,get(7)+'''

def validate_auto_v4(device):
    """The v4 fixtures at the v4 default weight 0.03 (the v5 Notebook trains at 0.3)."""
    previous=globals().get('STEP_DISTANCE_WEIGHT')
    globals()['STEP_DISTANCE_WEIGHT']=.03
    try:
        return _validate_auto_v4(device)
    finally:
        if previous is None: globals().pop('STEP_DISTANCE_WEIGHT')
        else: globals()['STEP_DISTANCE_WEIGHT']=previous
'''+'\n\n'+(HERE/'validate_auto_v5.py').read_text())
    patch(8,"auto_v4=validate_auto_v4(DEVICE))","auto_v4=validate_auto_v4(DEVICE),auto_v5=validate_auto_v5(DEVICE))")
    patch(8,"auto_v4=validate_auto_v4('cpu'))","auto_v4=validate_auto_v4('cpu'),auto_v5=validate_auto_v5('cpu'))")
    patch(8,"Path('forward_auto_v4_validation')","Path('forward_auto_v5_validation')")
    patch(8,"'auto_v4_validation',exc)","'auto_v5_validation',exc)")
    patch(8,"_v4_{datetime.now()","_v5_{datetime.now()")
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())

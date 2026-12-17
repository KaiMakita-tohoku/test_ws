import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from harness import load  # Triton @jit needs cell source in real files
CASE=HERE.parent/'forward_v3_3_validation'/'20261217_142700_527314'/'COMPILE_64lanes_rollout0.pt'


def main():
    with TemporaryDirectory() as folder:
        root=Path(folder)
        ns=load('reproduction_C_inequality_retreat_auto_forward_fast_v3_4_gpu.ipynb',root)
        print(ns['verify_brake_boundary']('cpu'))
        print(ns['replay_arm_case'](CASE,'cpu',root))
        print(ns['validate_statistics']('cpu',steps=4,rollouts=3,log_dir=root))
        torch=ns['torch']
        d=torch.load(CASE,weights_only=True,map_location='cpu')
        for key in ('reference_lane','actual_lane'):
            row=d[key]
            n=row['pre_reset.arm.brake_velocity'][6,0]/(
                row['pre_reset.arm.brake_velocity'][6,0]-row['pre_reset.arm.velocity'][6,0])
            print(key,'saved braking length inferred from age=1:',float(n))


if __name__=='__main__':
    main()

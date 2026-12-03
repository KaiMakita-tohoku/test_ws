"""Replay successful v2 holdout episodes with the embedded runtime."""
import argparse
import ast
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def activate():
    book=json.loads((ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v4.ipynb').read_text())
    source=next(''.join(c['source']) for c in book['cells'] if ''.join(c['source']).startswith('ARCHIVE=json.loads'))
    archive=json.loads(ast.literal_eval(ast.parse(source).body[0].value.args[0]))
    loader={}
    exec(archive['loader'],loader)
    loader['NotebookBundleLoader'](archive['sources'],archive['packages']).install()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('study',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    activate()
    from single_pickplace.env import DEFAULT_PHASES
    from single_pickplace.pickup_curriculum import generate,split_bank,validate_bank
    from single_pickplace.state import dump
    from single_pickplace.video import load_video_model
    from single_pickplace.rl.planar_grasp.config import TwistConfig
    config=TwistConfig(**json.loads((args.study/'protocol.json').read_text())['base_config'])
    def candidates():
        for case in sorted(args.study.glob('*/seed_*')):
            manifest=json.loads((case/'run_complete.json').read_text())['files']
            report,=[case/name for name in manifest if name.endswith('/best_checkpoint_evaluation.json')]
            model,_=load_video_model(case/'best_pickup_probe_single_ppo.zip',args.device)
            for episode in json.loads(report.read_text())['episodes']:
                if episode['reason']=='pickup_complete':
                    seed=int(episode['evaluation_seed'])
                    yield model,seed,f'{case.parent.name}/{case.name}/{seed}'
    bank=split_bank(generate(config,DEFAULT_PHASES[0],candidates(),args.device))
    report=validate_bank(config,DEFAULT_PHASES[0],bank,args.device)
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/'pickup_bank.json',bank)
    dump(args.output/'bank_validation.json',report)
    print(f'Validated {len(report)} snapshots')

if __name__=='__main__':
    main()

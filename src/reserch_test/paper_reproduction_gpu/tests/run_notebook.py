"""Execute a self-contained notebook in a fresh Python process for repeatable CPU validation."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('notebook', type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--benchmark', action='store_true')
    args=parser.parse_args()
    cells=json.loads(args.notebook.read_text())['cells']
    env={'__name__':'__main__'}
    for cell in cells[1:3]:
        exec(''.join(cell['source']),env)
    env.update(RUN_CPU_SMOKE_TEST=True,RUN_EXPORT=False)
    if args.benchmark:
        env.update(RUN_BENCHMARK=True,NUM_ENVS_LIST=[1,4],ENV_BACKEND='torch_cpu',DEVICE='cpu')
    result=env['run'](env)
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()

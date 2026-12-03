import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_notebook import bundle, ROOT

def activate():
    archive,_=bundle()
    ns={}
    exec(archive['loader'],ns)
    ns['NotebookBundleLoader'](archive['sources'],archive['packages']).install()
    return archive

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=('R0','R1','R2'),default='R1')
    parser.add_argument('--quick',action='store_true')
    args=parser.parse_args()
    archive=activate()
    from single_pickplace.rl.planar_grasp.config import TwistConfig
    from single_pickplace.region import generate_region
    from single_pickplace.state import dump
    from single_pickplace.workflow import validate
    config=TwistConfig(**archive['config'])
    region=archive['region']
    if region is None:
        region=generate_region(config)
        dump(ROOT/'region.json',region)
    from single_pickplace.transport import Reward
    result=validate(config,region,archive['witnesses'],'cpu',reward=Reward(variant=args.variant),extended=not args.quick)
    dump(ROOT/f'reward_validation_{args.variant}.json',result)
    print({key:(row['end'],row['sensor_grasp'],round(row['discounted'],3)) for key,row in result['cases'].items()})
    print(result['sensor_confusion'])

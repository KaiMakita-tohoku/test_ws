import ast
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def build():
    book=json.loads((ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v3.ipynb').read_text())
    for cell in book['cells']:
        if cell['cell_type']!='code':
            continue
        cell.update(outputs=[],execution_count=None)
        source=''.join(cell['source'])
        if source.startswith('ARCHIVE=json.loads'):
            node=ast.parse(source).body[0]
            archive=json.loads(ast.literal_eval(node.value.args[0]))
            modules=archive['sources']
            modules['single_pickplace.adaptive']=(ROOT/'src/adaptive.py').read_text()
            key='single_pickplace.pickup_curriculum'
            pickup=modules[key]
            pickup=pickup.replace('            stopped=0.',"""            import torch
            with torch.no_grad():
                tensor=model.policy.obs_to_tensor(obs)[0]
                distribution=model.policy.get_distribution(tensor).distribution
                initial_policy=dict(mean=distribution.mean[0].cpu().tolist(),
                    std=distribution.stddev[0].cpu().tolist(),
                    value=float(model.policy.predict_values(tensor)[0]))
            components={}
            discounted_components={}
            discounted_return=0.
            episode_step=0
            stopped=0.""")
            pickup=pickup.replace('obs,_,done,infos=trial.step(model.predict(obs,deterministic=True)[0])',"""obs,reward,done,infos=trial.step(model.predict(obs,deterministic=True)[0])
                discount=config.gamma**episode_step
                discounted_return+=discount*float(reward[0])
                for key,value in infos[0]['reward_components'].items():
                    components[key]=components.get(key,0.)+value
                    discounted_components[key]=discounted_components.get(key,0.)+discount*value
                episode_step+=1""")
            pickup=pickup.replace('projection_scales=scales,','''episode_reward_components=components, discounted_return=discounted_return,
                                discounted_reward_components=discounted_components, initial_policy=initial_policy,
                                projection_scales=scales,''')
            pickup=pickup.replace('            scales=[]','            scales=[]\n            endpoint_rejections={}\n            failed_replans=0')
            pickup=pickup.replace("                scales.append(float(arm.audit['goal_projection_scale']))","""                nonlocal failed_replans
                scales.append(float(arm.audit['goal_projection_scale']))
                failed_replans+=int(not arm.audit['replan_accepted'])
                for reason in arm.audit.get('projection_rejections',[]):
                    endpoint_rejections[reason]=endpoint_rejections.get(reason,0)+1""")
            pickup=pickup.replace('projection_scales=scales,','projection_scales=scales, endpoint_rejections=endpoint_rejections, failed_replans=failed_replans,')
            modules[key]=pickup
            (ROOT/'src/pickup_curriculum.py').write_text(pickup)

            key='single_pickplace.arm_projection'
            modules[key]=modules[key].replace('    bend_twist_scale=1.',"""    arm.projection_rejections=[]
    if not np.array_equal(requested,desired):arm.projection_rejections.append('action_bounds')
    if goal[0]!=desired[0]:arm.projection_rejections.append('swivel_bounds')
    bend_twist_scale=1.""").replace('    except ValueError:\n        anchor=', '    except ValueError as error:\n        arm.projection_rejections.append(str(error))\n        anchor=')
            key='single_pickplace.rl.planar_grasp.twist_arm'
            modules[key]=modules[key].replace("'projection_method':'independent_swivel_coupled_bend_twist'", "'projection_rejections':list(getattr(self,'projection_rejections',[])),\n            'projection_method':'independent_swivel_coupled_bend_twist'")
            for name,value in modules.items():
                compile(value,name,'exec')
                path=ROOT/'src/runtime'/Path(*name.split('.'))
                path=path/'__init__.py' if name in archive['packages'] else path.with_suffix('.py')
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(value)
            optional_bank=ROOT/'expanded_pickup_bank.json'
            if optional_bank.is_file():
                archive['expanded_pickup_bank']=json.loads(optional_bank.read_text())
            for key in ('arm_projection','rl.planar_grasp.twist_arm'):
                (ROOT/'src'/f'{key.split(".")[-1]}.py').write_text(modules['single_pickplace.'+key])
            source='ARCHIVE=json.loads('+repr(json.dumps(archive))+')\n'+source[source.index('_loader='):]
        source=re.sub(r'(?m)^(RUN_\w+\s*=\s*)True\b',r'\g<1>False',source)
        source=source.replace("OUTPUT=Path.cwd()/('single_ppo_curriculum_v3_'+","OUTPUT=Path.cwd()/('single_ppo_curriculum_v4_'+")
        cell['source']=source.splitlines(True)
    source=(ROOT/'src/cell.py').read_text()
    compile(source,'v4_cell','exec')
    book['cells'].insert(-1,dict(cell_type='code',id='adaptive-v4',metadata={},outputs=[],execution_count=None,source=source.splitlines(True)))
    (ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v4.ipynb').write_text(json.dumps(book,ensure_ascii=False))

if __name__=='__main__':
    build()

"""Explicit bounded training smoke, independent of successful-policy claims."""
from dataclasses import replace
from .env import Phase
from .training import train,optimizer_steps
from .state import dump
from pathlib import Path
from .experiment_logs import recorded,save_json

@recorded('short_training')
def short_training_check(config,bank,directory,device='cpu'):
    cfg=replace(config,duration=.2,n_epochs=1,batch_size=64)
    phases=[Phase('smoke1',(1.,0.,0.),pickup_only=True,min_steps=0,max_steps=128,advance_rule='steps'),
            Phase('smoke2',(1.,0.,0.),pickup_only=True,min_steps=0,max_steps=128,advance_rule='steps')]
    try:
        model,report=train(cfg,[],[],phases,directory,device=device,robots=64,rollout_steps=2,
            eval_updates=1,selection_seeds=[20000],evaluation_mode='pickup_only',show_progress=False)
    finally:
        if Path(directory).exists():dump(Path(directory)/'test_only.json',{'test_only':True,'exclude_from_automatic_model_selection':True})
    result={'training_timesteps':report['training_timesteps'],'model_initializations':report['model_initializations'],
            'optimizer_replacements':report['optimizer_replacements'],'optimizer_steps':optimizer_steps(model),
            'all_parameters_trainable':report['all_parameters_trainable'],'success_rate_claim':False}

    save_json(Path(directory)/'short_training_result.json',result)
    return result

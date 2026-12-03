"""Optional held-out fixed-state model selection, independent of reward-best."""
import json
from pathlib import Path
from .position_experiment import read_manifest,snapshot
from .oscillation_diagnostics import save_csv


def selection_score(metrics):
    return (metrics['success'],metrics['position_condition_achieved'],
            -metrics['final_yaw_error_rad'],-metrics['final_position_error_m'])


def make_selection_callback(states,config,scene,output,frequency):
    from stable_baselines3.common.callbacks import BaseCallback
    class SelectionCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.manifest=read_manifest(states);self.best=None;self.rows=[]
            self.output=Path(output)/'success_selection'

        def record(self):
            metrics=snapshot(self.model,config,scene,self.manifest,len(self.manifest['states']))
            score=selection_score(metrics)
            self.output.mkdir(parents=True,exist_ok=True)
            row={'steps':int(self.num_timesteps),**metrics}
            self.rows.append(row);save_csv(self.output/'evaluations.csv',self.rows)
            if self.best is None or score>self.best:
                target=self.output/f'best_step_{self.num_timesteps:09d}.zip'
                if target.exists():
                    raise FileExistsError(target)
                self.model.save(target)
                self.best=score
                (self.output/'best.json').write_text(json.dumps({'model':str(target),'states':str(states),
                    'score_order':['success','position_condition_achieved','negative_yaw_error','negative_position_error'],
                    **row},indent=2),encoding='utf-8')
            for key,value in row.items():
                self.logger.record('heldout_selection/'+key,value)

        def _on_training_start(self):
            self.record()

        def _on_step(self):
            if self.n_calls%frequency==0:
                self.record()
            return True

        def _on_training_end(self):
            if self.rows[-1]['steps']!=self.num_timesteps:
                self.record()
    return SelectionCallback()

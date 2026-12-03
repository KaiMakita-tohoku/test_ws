"""Throttled Colab output and readable progress snapshots; no GPU queries."""
from pathlib import Path
import json,time
from stable_baselines3.common.callbacks import BaseCallback
from .state import dump

def percent(value):return '--' if value is None else f'{100*value:.1f}%'

class TrainingProgress(BaseCallback):
    def __init__(self,directory,raw_env,interval_seconds=10.,enabled=True):
        super().__init__()
        self.directory=Path(directory);self.raw_env=raw_env
        self.interval=max(0.,float(interval_seconds));self.enabled=enabled
        self.started=time.monotonic();self.last_print=-float('inf')
        self.last_steps=0;self.phase=None;self.phase_begin=0;self.budget=0
        self.phase_started=self.started

    def set_phase(self,phase,index,count,begin,budget):
        self.phase=phase;self.phase_index=index+1;self.phase_count=count
        self.phase_begin=begin;self.budget=budget;self.last_steps=begin
        self.phase_started=time.monotonic()
        self.status('Phase開始',weights=list(phase.weights),pickup_only=phase.pickup_only)

    def status(self,status,**extra):
        if not self.enabled:return
        now=time.monotonic();self.last_print=now
        record={'status':status,'phase':self.phase.name if self.phase else None,
          'phase_index':getattr(self,'phase_index',None),'phase_count':getattr(self,'phase_count',None),
          'total_steps':self.last_steps,'phase_steps':self.last_steps-self.phase_begin,
          'phase_step_ceiling':self.budget,'elapsed_seconds':now-self.started,**extra}
        temporary=self.directory/'progress.tmp.json';dump(temporary,record)
        temporary.replace(self.directory/'progress.json')
        with (self.directory/'progress.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
        prefix=f'[{record["phase"] or "準備"} {status}]'
        if status=='学習中':
            metrics=extra['training_metrics']
            eta='--' if extra['ceiling_eta_seconds'] is None else f'{extra["ceiling_eta_seconds"]/60:.1f} 分'
            print(f'{prefix} {record["phase_steps"]:,}/{self.budget:,} 遷移（Phase上限）'
              f' | 累計 {self.last_steps:,} | {extra["transitions_per_second"]:.0f} 遷移/秒'
              f' | 上限まで約 {eta}'
              f' | 直近{metrics["episodes"]}話: Aの把持 {percent(metrics["normal_pickup_rate"])}'
              f'・混合配置 {percent(metrics["placement_success_rate"])}',flush=True)
        elif status=='評価中' and 'evaluation_kind' in extra:
            print(f'{prefix} {extra["evaluation_kind"]}: {extra["completed"]}/{extra["episodes"]}話完了'
              f' | 評価経過 {extra["evaluation_elapsed_seconds"]:.0f}秒',flush=True)
        elif status=='独立評価結果':
            e=extra['evaluation_metrics'];text=prefix
            if 'original_start' in e:
                a=e['original_start']
                text+=f' 元初期状態・通し: 把持 {percent(a["normal_pickup_rate"])}'
                text+=f'・到達 {percent(a.get("transport_arrival_rate"))}・配置 {percent(a["placement_success_rate"])}'
            if 'pickup_probe' in e:text+=f' | 把持のみ評価 {percent(e["pickup_probe"]["normal_pickup_rate"])}'
            for key,label in (('B','短距離保持'),('C','長距離保持')):
                if key in e:text+=f' | {label}の配置 {percent(e[key]["placement_success_rate"])}'
            print(text,flush=True)
        else:
            print(f'{prefix} 累計 {self.last_steps:,} 遷移'
              +(f' | A/B/C={extra["weights"]}' if 'weights' in extra else ''),flush=True)

    def _emit_training(self,force=False):
        if not self.enabled:return
        now=time.monotonic()
        if not force and now-self.last_print<self.interval:return
        # No device utilization queries or tensor synchronization in this path.
        from .training import summarize
        self.last_steps=int(self.model.num_timesteps)
        elapsed=max(now-self.phase_started,1e-9)
        # Time includes evaluation pauses; the reported rate/ETA is wall-clock.
        rate=(self.last_steps-self.phase_begin)/elapsed
        metrics=summarize(self.raw_env.completed)
        self.status('学習中',transitions_per_second=rate,
            ceiling_eta_seconds=max(0,self.budget-(self.last_steps-self.phase_begin))/rate if rate>0 else None,
            training_metrics=metrics)

    def _on_training_start(self):self._emit_training(force=True)
    def _on_step(self):
        self._emit_training()
        return True
    def _on_training_end(self):self._emit_training(force=True)

    def evaluation_tick(self,kind,completed,episodes,elapsed):
        if not self.enabled:return
        if elapsed>0 and completed!=episodes and time.monotonic()-self.last_print<self.interval:return
        self.status('評価中',evaluation_kind=kind,completed=completed,episodes=episodes,
            evaluation_elapsed_seconds=elapsed)

    def evaluation_result(self,evaluation):
        self.status('独立評価結果',evaluation_metrics={key:value['metrics'] for key,value in evaluation.items()})

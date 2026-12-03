"""Read-only study analysis: raw CSV plus eight shared-axis figures, no selection by KL."""
from pathlib import Path
import csv,json,math
import numpy as np
from .experiment_logs import save_json

def _json(path,default):return json.loads(path.read_text()) if path.exists() else default
def _lines(path):
    rows=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:pass # raw incomplete JSONL remains in the ZIP
    return rows

def _csv(path,rows):
    keys=['variant','seed','training_timesteps']
    keys+=[k for k in sorted({k for row in rows for k in row}) if k not in keys]
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)

def generate_stability_analysis(directory):
    directory=Path(directory);protocol=_json(directory/'protocol.json',{})
    if not protocol:return {'summary':{},'note':'No study protocol yet'}
    output=directory/'analysis';output.mkdir(exist_ok=True)
    selection=[];updates=[];run_summaries=[];case_keys=[]
    for variant,*_ in protocol['variants']:
        for seed in protocol['training_seeds']:
            case=directory/variant/f'seed_{seed}';case_keys.append((variant,seed))
            curve=_json(case/'learning_curve.json',[])
            for point in curve:
                metrics=point.get('independent_evaluation',{}).get('pickup_probe',{}).get('metrics',{})
                row={'variant':variant,'seed':seed,'training_timesteps':point['training_timesteps'],
                     'elapsed_wall_seconds':point.get('elapsed_training_wall_seconds'),
                     'selection_evaluation_seconds':point.get('selection_evaluation_seconds')}
                for key in ('episodes','normal_pickup_rate','normal_pickup_count','body_collision_rate','out_of_bounds_rate',
                            'finger_penetration_rate','left_finger_penetration_rate','right_finger_penetration_rate',
                            'timeout_rate','grasp_time_mean_s','episode_return_mean'):
                    row[key]=metrics.get(key)
                for key,value in metrics.get('termination_counts',{}).items():row['termination_'+key]=value/max(1,metrics.get('episodes',0))
                for key,value in metrics.get('episode_reward_component_mean',{}).items():row['episode_reward_'+key]=value
                for key,value in point.get('training_mixture',{}).get('all',{}).items():
                    if isinstance(value,(int,float)) or value is None:row['training_'+key]=value
                selection.append(row)
            raw=_lines(case/'stability_updates.jsonl')
            for point in raw:
                row={'variant':variant,'seed':seed,'training_timesteps':point['training_timesteps']}
                for key,value in point.items():
                    if isinstance(value,(int,float,str,bool)) or value is None:row[key]=value
                for key,value in point.get('metrics',{}).items():row[key.removeprefix('train/')]=value
                for key,value in point.get('reward_component_mean_per_transition',{}).items():row['transition_reward_'+key]=value
                row['memory_json']=json.dumps(point.get('memory',{}),sort_keys=True)
                updates.append(row)
            saved=_json(case/'run_result.json',{})
            if curve:
                from .update_stability import stability_summary
                summary=stability_summary(curve)
                summary.update(saved);summary['variant']=variant;summary['seed']=seed
                summary['completed']=(case/'run_complete.json').exists()
                summary['kl_early_stop_count']=sum(bool(r.get('target_kl_early_stop')) for r in raw)
                summary['epochs_entered_total']=sum(r.get('epochs_entered',0) for r in raw)
                summary['epochs_completed_total']=sum(r.get('epochs_completed',0) for r in raw)
                summary['optimizer_steps_cumulative']=raw[-1].get('optimizer_steps_cumulative') if raw else None
                summary['collection_seconds_total']=sum(r.get('collection_seconds',0.) for r in raw)
                summary['ppo_update_seconds_total']=sum(r.get('ppo_update_seconds',0.) for r in raw)
                summary['selection_evaluation_seconds_total']=sum(p.get('selection_evaluation_seconds',0.) for p in curve)
                run_summaries.append(summary)
    _csv(output/'selection_curve_raw.csv',selection);_csv(output/'ppo_updates_raw.csv',updates)
    summary={}
    for variant,*_ in protocol['variants']:
        rows=[r for r in run_summaries if r['variant']==variant and r['completed']]
        summary[variant]={'completed_training_seeds':[r['seed'] for r in rows],'n':len(rows),'metrics':{}}
        for key in ('first_positive_timestep','best_pickup_rate','final_pickup_rate','late_half_mean_pickup_rate',
                    'peak_to_final_drop','best_holdout_pickup_rate','final_holdout_pickup_rate','best_vs_final_holdout_delta',
                    'training_wall_seconds','kl_early_stop_count'):
            values=[r[key] for r in rows if r.get(key) is not None]
            summary[variant]['metrics'][key]={'values':values,'mean':float(np.mean(values)) if values else None,
              'std_across_seeds':float(np.std(values)) if values else None,'n_observed':len(values),
              'per_seed':{str(r['seed']):r.get(key) for r in rows},'range':[min(values),max(values)] if values else None}
    result={'summary':summary,'runs':run_summaries,'selection_points':len(selection),'ppo_updates':len(updates),
      'raw_data_preserved':True,'smoothing_applied':False,'statistically_sufficient_reproducibility':False,
      'automatic_winner':None,'note':'Two training seeds are exploratory. Compare acquisition, peak, final, late performance, holdout gap and time; small KL/clip alone is not a win.'}
    save_json(output/'analysis_summary.json',result)
    _plots(output,case_keys,selection,updates)
    return result

def _plots(output,cases,selection,updates):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    colors={'baseline':'#1f77b4','gentle':'#ff7f0e','gentle_kl':'#2ca02c'}
    seeds=list(dict.fromkeys(seed for _,seed in cases));styles=['-','--',':','-.']
    def figure():
        f=Figure(figsize=(10,6));FigureCanvasAgg(f);return f
    def draw(number,title,data,xkey,ykey,rate=False):
        fig=figure();ax=fig.add_subplot(111);all_x=[]
        for variant,seed in cases:
            rows=[r for r in data if r['variant']==variant and r['seed']==seed and r.get(xkey) is not None and r.get(ykey) is not None]
            if not rows:continue
            x=[r[xkey] for r in rows];y=[r[ykey] for r in rows];all_x.extend(x)
            ax.plot(x,y,linestyle=styles[seeds.index(seed)%len(styles)],color=colors[variant],label=f'{variant} / {seed}',alpha=.85)
        ax.set(title=title,xlabel='Wall time (seconds)' if xkey=='elapsed_wall_seconds' else 'Training transitions',ylabel=ykey)
        if all_x:ax.set_xlim(0,max(all_x)*1.02 if max(all_x)>0 else 1)
        if rate:ax.set_ylim(0,1)
        if ax.lines:ax.legend()
        ax.grid(alpha=.25);fig.tight_layout()
        fig.savefig(output/f'{number:02d}_{title}.png',dpi=140);fig.savefig(output/f'{number:02d}_{title}.svg')
    draw(1,'normal_pickup_rate',selection,'training_timesteps','normal_pickup_rate',True)
    draw(2,'mean_episode_return',selection,'training_timesteps','episode_return_mean')
    fig=Figure(figsize=(14,max(4,4*math.ceil(len(cases)/3))));FigureCanvasAgg(fig)
    axes=fig.subplots(math.ceil(len(cases)/3),min(3,len(cases)),squeeze=False,sharex=True,sharey=True)
    reasons=sorted({k for row in selection for k in row if k.startswith('termination_')})
    maximum=max((r['training_timesteps'] for r in selection),default=1)
    for ax,(variant,seed) in zip(axes.flat,cases):
        rows=[r for r in selection if r['variant']==variant and r['seed']==seed]
        for reason in reasons:ax.plot([r['training_timesteps'] for r in rows],[r.get(reason,0.) for r in rows],label=reason.removeprefix('termination_'))
        ax.set(title=f'{variant} / {seed}',ylim=(0,1),xlim=(0,maximum*1.02),xlabel='Training transitions',ylabel='Termination fraction');ax.grid(alpha=.25)
    for ax in list(axes.flat)[len(cases):]:ax.set_visible(False)
    if reasons:axes.flat[0].legend(fontsize=7)
    fig.tight_layout();fig.savefig(output/'03_termination_rates.png',dpi=140);fig.savefig(output/'03_termination_rates.svg')
    for number,key in ((4,'approx_kl'),(5,'clip_fraction'),(6,'value_loss'),(7,'explained_variance')):
        draw(number,key,updates,'training_timesteps',key)
    draw(8,'wall_time_vs_pickup',selection,'elapsed_wall_seconds','normal_pickup_rate',True)


def find_stability_directory(explicit=None,search_roots=()):
    if explicit is not None:
        path=Path(explicit).expanduser().resolve()
        if not (path/'protocol.json').exists():raise FileNotFoundError('Stability protocol not found: '+str(path))
        return path
    candidates=[]
    for root in search_roots:
        root=Path(root).resolve()
        for p in [root/'ppo_update_stability/protocol.json',*root.glob('single_ppo_curriculum_v2_*/ppo_update_stability/protocol.json')]:
            if p.is_file() and _json(p,{}).get('study_kind')=='v2_ppo_stability_v2':candidates.append(p)
    if not candidates:raise FileNotFoundError('保存済みv2安定性比較がありません。PPO_STABILITY_DIRECTORYを指定してください。')
    return max(candidates,key=lambda p:p.stat().st_mtime_ns).parent

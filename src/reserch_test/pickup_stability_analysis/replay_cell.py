RUN_PICKUP_DIAGNOSTICS = False
PICKUP_STUDY = None
PICKUP_SEEDS = [90000, 90001]
PICKUP_VIDEO_SEEDS = [90000]

if RUN_PICKUP_DIAGNOSTICS:
    import json
    import uuid
    import numpy as np
    from pathlib import Path
    from single_pickplace.env import MixedTaskEnv, Phase
    from single_pickplace.state import dump
    from single_pickplace.video import _row, export_video, load_video_model

    def replay_pickup(model, config, seed):
        env = MixedTaskEnv(config, 1, DEVICE, Phase('pickup_replay',(1.,0.,0.),pickup_only=True),
                           (), seed=seed, collect=False, auto_reset=False,evaluation=True)
        try:
            env._reset_indices([0],[seed])
            obs = env.observation().cpu().numpy()
            trace = [_row(env)]
            arm = env.references[0].arm
            events = []
            finish = arm.finish_replan
            def capture_replan(*args, **kwargs):
                finish(*args, **kwargs)
                events.append(dict(arm.audit,time=float(env.time[0])))
            arm.finish_replan = capture_replan
            components = {}
            discounted = 0.
            while True:
                action = model.predict(obs, deterministic=True)[0]
                offset = len(events)
                obs, reward, done, infos = env.step(action)
                info = infos[0]
                row = _row(env, info)
                grip = env.references[0].gripper
                base = np.asarray(row['base'])
                obj = np.asarray(row['object_pose_world'])
                c,s = np.cos(base[2]),np.sin(base[2])
                delta = obj[:2]-base[:2]
                relative = env.state()[-1][0].cpu().numpy()
                requested = env.targets[0].cpu().numpy()
                actual = env.u[0].cpu().numpy()
                dt = row['t']-trace[-1]['t']
                row.update(base_relative_object=(np.array([[c,s],[-s,c]])@delta).tolist(),
                           base_object_distance_m=float(np.linalg.norm(delta)), base_object_yaw_rad=float(obj[2]-base[2]),
                           ee_relative_object=relative.tolist(), ee_object_yaw_rad=float(obj[2]-row['yaw']),
                           ee_distance_m=float(np.linalg.norm(relative)), ee_velocity_m_s=((np.array(row['ee'])-trace[-1]['ee'])/dt).tolist(),
                           qdd=env.qdd[0].cpu().tolist(), requested_control_rad=requested.tolist(),
                           control_error_rad=(requested-actual).tolist(), actual_control_rad=actual.tolist(),
                           action=action[0].tolist(), replans=events[offset:], geometric_grasp=bool(grip.geometric_grasp),
                           entry_history=dict(grip.entry_state), speed_gate=row['v']>=config.minimum_grasp_speed,
                           reward_components=info['reward_components'], reward=float(reward[0]))
                for key,value in row['reward_components'].items():
                    components[key] = components.get(key,0.)+value
                discounted += config.gamma**(len(trace)-1)*row['reward']
                trace.append(row)
                if done[0]:
                    break
            reason=info['reason']
            primary={'pickup_complete':'success','body_collision':'body_collision','finger_penetration':'finger_penetration',
                     'stopped_grasp':'insufficient_grasp_speed'}.get(reason,'undetermined')
            projection = any(x.get('goal_projection_scale',1.)<1.-1e-8 for x in events)
            report=dict(seed=seed,config=vars(config),display_end_reason=reason,recorded_seconds=trace[-1]['t'],
                        primary=primary, secondary_evidence=['projection_observed'] if projection else [],
                        closest=min(trace[1:],key=lambda row:row['ee_distance_m']),
                        min_base_object_m=min(row['base_object_distance_m'] for row in trace[1:]),
                        stopped_seconds=sum(b['t']-a['t'] for a,b in zip(trace,trace[1:]) if abs(b['v'])<.01),
                        replan_count=len(events),replan_success_rate=np.mean([x['replan_accepted'] for x in events]).item() if events else None,
                        cumulative_components=components,undiscounted_return=sum(components.values()),discounted_return=discounted)
            return trace, report
        finally:
            env.close()

    study=Path(PICKUP_STUDY)
    protocol=json.loads((study/'protocol.json').read_text())
    destination=Path(OUTPUT)/f'pickup_diagnostics_{uuid.uuid4().hex[:8]}'
    destination.mkdir()
    summaries=[]
    for variant,*_ in protocol['variants']:
        for training_seed in protocol['training_seeds']:
            for label,filename in [('best','best_pickup_probe_single_ppo.zip'),('final','latest_single_ppo.zip')]:
                model,config=load_video_model(study/variant/f'seed_{training_seed}'/filename,DEVICE)
                for seed in PICKUP_SEEDS:
                    trace,report=replay_pickup(model,config,seed)
                    report.update(variant=variant,training_seed=training_seed,checkpoint=label)
                    episode=destination/variant/str(training_seed)/label/str(seed)
                    episode.mkdir(parents=True)
                    dump(episode/'trace.json',trace)
                    dump(episode/'episode.json',report)
                    summaries.append(report)
                    dump(destination/'summary.json',summaries)
                    if seed in PICKUP_VIDEO_SEEDS:
                        export_video(trace,report,episode/'video')
    print(destination)

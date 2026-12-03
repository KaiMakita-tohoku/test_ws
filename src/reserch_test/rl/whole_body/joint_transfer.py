"""Explicit Stage 1 -> Stage 2 layer expansion. Fresh optimizer, no resume claim."""
import torch
from ..policy_tools import load_ppo,policy_experiment
from .joint_core import COMMON_NAMES,STAGE2_NAMES


def initialize_from_stage1(model,source_path):
    target=model.get_env().envs[0].unwrapped.core.config
    source_config,source_settings,_,_=policy_experiment(source_path)
    if source_config.observation_mode!='joint_camera_stage1_v1' or target.observation_mode!='joint_camera_stage2_v1':
        raise ValueError('Explicit transfer requires joint-camera Stage 1 -> Stage 2')
    from .action_audit import BoundedMeanPolicy
    target_mode='tanh' if isinstance(model.policy,BoundedMeanPolicy) else 'linear'
    if source_settings.actor_mean_mode!=target_mode:raise ValueError('Stage transfer actor mean modes differ; use the same --actor-mean-mode')
    for name in ('joint_lower','joint_upper','joint_speed','position_scale','object_size_scale','camera','urdf','gripper_opening'):
        if getattr(source_config,name)!=getattr(target,name):raise ValueError(f'Transfer observation/action semantics differ: {name}')
    source=load_ppo(source_path,str(model.device),len(COMMON_NAMES))
    if source.action_space.shape!=(5,) or model.action_space.shape!=(7,) or model.observation_space.shape!=(len(STAGE2_NAMES),):
        raise ValueError('Stage transfer dimension mismatch')
    original=source.policy.state_dict();expanded=model.policy.state_dict();report={}
    if set(original)!=set(expanded):raise ValueError('Stage transfer requires the same MLP policy architecture')
    for key,value in original.items():
        dest=expanded[key]
        if key in ('mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight'):
            if dest.shape[0]!=value.shape[0] or value.shape[1]!=len(COMMON_NAMES) or dest.shape[1]!=len(STAGE2_NAMES):raise ValueError('MLP input architecture mismatch')
            dest.zero_();dest[:,:len(COMMON_NAMES)].copy_(value);report[key]='common inputs copied; 40 new input columns zero'
        elif key in ('action_net.weight','action_net.bias','log_std'):
            if value.shape[0]!=5 or dest.shape[0]!=7 or value.shape[1:]!=dest.shape[1:]:raise ValueError('MLP action architecture mismatch')
            dest[2:].copy_(value);report[key]='arm outputs 0:5 -> 2:7; base outputs retain fresh initialization'
        elif value.shape==dest.shape:
            dest.copy_(value);report[key]='copied'
        else:raise ValueError(f'Unsupported stage transfer tensor: {key}')
    model.policy.load_state_dict(expanded,strict=True)
    return {'source_model':str(source_path),'optimizer':'fresh','layers':report,
            'warning':'Arm means initially agree for common observations; success and mobile grasp transfer are not guaranteed.'}

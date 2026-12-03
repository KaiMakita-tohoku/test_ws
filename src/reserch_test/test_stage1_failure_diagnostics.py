"""Short diagnostic invariants. No learning, reward or controller mutation."""
from pathlib import Path
from types import SimpleNamespace
import copy
import unittest
import numpy as np
from reserch_test.rl.configs import load_config
from reserch_test.manipulator_environment import Scene
from reserch_test.rl.whole_body.joint_core import JointPositionCore
from reserch_test.rl.whole_body.joint_motion import JointReference
from reserch_test.rl.whole_body.stage1_failure_diagnostics import (
    reference_audit,containment,geometry_row,run_case,summarize,policy_output,encoded_q,production_check,discounted_timeout_bootstrap)


def config_scene():
    c,_,d=load_config(Path(__file__).parent/'rl/experiments/joint_stage1.json')
    return c,Scene.from_dict(d['scene'])


class FailureDiagnosticsTests(unittest.TestCase):
    def test_limiter_audit_matches_real_generator(self):
        g=JointReference(np.zeros(5),-np.ones(5),np.ones(5),1.,2.);rng=np.random.default_rng(3)
        for _ in range(60):
            target=rng.uniform(-2,2,5);audit=reference_audit(g,target,.02);q,_,_=g.step(target,.02)
            np.testing.assert_allclose(q,audit['q_reference'],atol=1e-12)
        self.assertEqual(audit['acceleration_limit_active'].shape,(5,))

    def test_whole_object_signed_margin(self):
        corners=np.array([[x,y,z] for x in (-.1,.1) for y in (-.02,.02) for z in (-.02,.02)])
        margin=containment(corners,np.array([-.05]*3),np.array([.05]*3))
        self.assertAlmostEqual(margin[0,0],-.05);self.assertAlmostEqual(margin[1,0],-.05)
        self.assertGreater(margin[:,1:].min(),0.)  # centre inside is insufficient

    def test_known_grasp_pose_geometry(self):
        c,s=config_scene();core=JointPositionCore(c,s);core.reset(seed=1)
        core.joints.q[0]-=.3;core.sync_robot();r=geometry_row(core)
        self.assertTrue(r['orientation_ok']);self.assertTrue(r['static_closure_possible'])
        self.assertGreater(r['static_min_margin_m'],0.)

    def test_gamma_uses_policy_steps_not_physics_samples(self):
        rows=[]
        for before,t,index,reward in [(0.,.02,0,1.),(.02,.04,0,2.),(.1,.12,1,3.)]:
            rows.append(dict(time_before=before,t=t,control_index=index,policy_update=False,reward=reward,reward_time=reward,gripper='OPEN'))
        core=SimpleNamespace(episode_return=6.,last_info={'reason':'timeout'},drive=SimpleNamespace(time=.12))
        result=summarize(core,rows,.5,{})
        self.assertEqual(result['return_value'],6.);self.assertEqual(result['discounted_return'],4.5)
        self.assertEqual(result['discounted_components']['time'],4.5)
        self.assertEqual(discounted_timeout_bootstrap(.5,2,4.,True),1.)
        self.assertEqual(discounted_timeout_bootstrap(.5,2,4.,False),0.)

    def test_same_initial_state_success_vs_hold(self):
        c,s=config_scene();q=np.array(c.initial_q);q[0]-=.3
        success,rows,_,initial=run_case(c,s,None,'script_success',1,q)
        hold,holdrows,_,holdinitial=run_case(c,s,None,'no_detection_timeout',1,q)
        self.assertEqual(initial,holdinitial);self.assertEqual(success.last_info['reason'],'success');self.assertEqual(hold.last_info['reason'],'timeout')
        a=summarize(success,rows,.99,initial);b=summarize(hold,holdrows,.99,holdinitial)
        self.assertGreater(a['return_value'],b['return_value']);self.assertGreater(a['discounted_return'],b['discounted_return'])
        self.assertIs(success.config,c);self.assertIs(hold.config,c)

    def test_raw_gaussian_means_are_not_clipped_prediction(self):
        import torch
        from stable_baselines3 import PPO
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        c,s=config_scene();env=BaseTrajectoryEnv(c,s);obs,_=env.reset(seed=1)
        policy=PPO('MlpPolicy',env,n_steps=8,batch_size=8,seed=1,device='cpu')
        expected=np.array([-2.,.5,1.,1.5,-.1],np.float32)
        with torch.no_grad():
            policy.policy.action_net.weight.zero_();policy.policy.action_net.bias.copy_(torch.as_tensor(expected))
        raw,std,action=policy_output(policy,obs)
        np.testing.assert_allclose(raw,expected);np.testing.assert_allclose(action,np.clip(expected,-1,1));self.assertTrue((std>0).all())
        # A constant known goal also checks exact production-loop equivalence
        # and snapshot copying with a real SB3 policy, without learn().
        q=np.array(c.initial_q);q[0]-=.3;command=encoded_q(env.core,q)
        with torch.no_grad():policy.policy.action_net.bias.copy_(torch.as_tensor(command))
        core,rows,snapshot,initial=run_case(c,s,policy,'ppo',1,q)
        self.assertTrue(production_check(c,s,policy,1,core,rows)['ordinary_100ms_rollout_matches_split_diagnostic'])
        frozen=copy.deepcopy(snapshot['core'].joints.q)
        branch,branchrows,_,_=run_case(c,s,policy,'hold_detection_actual',1,q,snapshot)
        np.testing.assert_array_equal(snapshot['core'].joints.q,frozen)
        count=len(snapshot['rows']);self.assertEqual(branchrows[:count],snapshot['rows'])
        self.assertGreater(np.linalg.norm([branchrows[count][f'qd_actual_{i}'] for i in range(1,6)]),0.)
        env.close()


if __name__=='__main__':unittest.main()

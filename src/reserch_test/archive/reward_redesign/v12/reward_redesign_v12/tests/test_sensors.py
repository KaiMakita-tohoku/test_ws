import sys
from pathlib import Path
import math
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from check import activate

ARCHIVE=activate()
from single_pickplace.sensors import Sensors, camera, project, ir_break, rotate, estimate, lidar
from single_pickplace.transport import TransportEnv, Reward, pbrs
from single_pickplace.rl.planar_grasp.config import TwistConfig


def tensor(values):
    return torch.tensor(values,dtype=torch.float64)


class SensorTests(unittest.TestCase):
    def test_pinhole_all_boundaries(self):
        c=Sensors(camera_fov=math.pi/2,camera_near=.05,camera_far=2.)
        points=tensor([[1,0],[1,1],[1,-1],[1,1.1],[-1,0],[.01,0],[3,0]])
        actual=project(points,c,torch.zeros(len(points),dtype=torch.bool))
        torch.testing.assert_close(actual,tensor([[1,0,0],[1,-1,0],[1,1,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0]]))

    def test_occlusion(self):
        c=Sensors(camera_offset=(0,0))
        origin=tensor([[0,0]])
        target=tensor([[1,0]])
        self.assertEqual(camera(origin,tensor([0]),target,tensor([[.5,0]]),tensor([0]),tensor([[.1,.1]]),c)[0,0],0)
        self.assertEqual(camera(origin,tensor([0]),target,tensor([[1.5,0]]),tensor([0]),tensor([[.1,.1]]),c)[0,0],1)

    def test_arm_and_base_transforms(self):
        c=Sensors(camera_offset=(0,0),camera_fov=math.pi/2)
        object_xy=tensor([[1,.2]])
        empty=(tensor([]).reshape(0,2),tensor([]),tensor([]).reshape(0,2))
        initial=camera(tensor([[0,0]]),tensor([0]),object_xy,*empty,c)
        moved=camera(tensor([[.5,0]]),tensor([0]),object_xy,*empty,c)
        rotated=camera(tensor([[0,0]]),tensor([.2]),object_xy,*empty,c)
        self.assertAlmostEqual(float(initial[0,1]),-.2)
        self.assertAlmostEqual(float(moved[0,1]),-.4)
        self.assertGreater(float(rotated[0,1]),float(initial[0,1]))
        torch.testing.assert_close(rotate(tensor([[1,0]]),tensor([-math.pi/2])),tensor([[0,-1]]))

    def test_ir_independent_of_camera(self):
        cfg=Sensors()
        relative=tensor([[cfg.ir_x,0],[.5,0]])
        self.assertEqual(ir_break(relative,tensor([0,0]),tensor([.09,.09]),tensor([.04,.04,.09]),cfg).tolist(),[True,False])
        self.assertEqual(project(relative,cfg,torch.tensor([True,False]))[:,0].tolist(),[0,1])

    def test_lidar_mount_and_footprint_clearance(self):
        params=Sensors(lidar_offset=(.1,0),lidar_beams=4,lidar_range=2.)
        rays,clearance=lidar(tensor([[0,0,0]]),tensor([[1,0]]),tensor([0]),
                             tensor([[.2,.2]]),params,tensor([-.3,-.2]),tensor([.3,.2]))
        self.assertAlmostEqual(float(rays[0,0]),.7)
        self.assertAlmostEqual(float(clearance[0]),.5)
        self.assertEqual(rays[0,1:].tolist(),[2.,2.,2.])

    def test_motion_and_dwell(self):
        c=Sensors(dwell=.04)
        active=torch.tensor([True,True])
        false=torch.tensor([False,False])
        hold,t,moving=estimate(active,tensor([.04,.04]),active,tensor([.21,0]),false,false,tensor([0,0]),false,tensor([.02,.02]),c,.09,.2)
        self.assertFalse(hold.any())
        hold,_,_=estimate(active,tensor([.04,.04]),active,tensor([.21,0]),false,hold,t,moving,tensor([.02,.02]),c,.09,.2)
        self.assertEqual(hold.tolist(),[True,False])

    def test_grasp_confirmation_cannot_happen_below_speed_threshold(self):
        c=Sensors()
        yes=torch.tensor([True])
        no=torch.tensor([False])
        hold,_,_=estimate(yes,tensor([.04]),yes,tensor([.19]),no,no,tensor([.04]),yes,
                          tensor([.02]),c,.09,.2)
        self.assertFalse(bool(hold[0]))

    def test_observation_aliases_and_missing_camera_potential(self):
        c=TwistConfig(**ARCHIVE['config'])
        env=TransportEnv(c,1,'cpu',ARCHIVE['region'],Reward(camera_center=2),auto_reset=False)
        try:
            obs=env.observation().clone()
            env.carrying[0]=True
            env.normal[0]=True
            env.picked_up[0]=True
            torch.testing.assert_close(env.observation(),obs,rtol=0,atol=0)
            env.camera_output[0]=tensor([1,0,0])
            self.assertEqual(float(env._potential()[0,5]),2.)
            env.camera_output[0]=tensor([0,0,0])
            self.assertEqual(float(env._potential()[0,5]),0.)
        finally:
            env.close()

    def test_camera_loss_does_not_improve_potential(self):
        # An unseen target contributes exactly zero camera potential.
        camera_score=lambda sample:sample[:,0]*torch.exp(-sample[:,1:].norm(dim=-1))
        projected=project(tensor([[1,0],[1,0]]),Sensors(),torch.tensor([False,True]))
        value=camera_score(projected)
        self.assertEqual(value.tolist(),[1,0])
        self.assertLess(float(pbrs(value[:1],value[1:],.99,torch.tensor([False]),torch.tensor([True]))[0]),0)

    def test_control_step_pbrs_and_autoreset(self):
        torch.testing.assert_close(pbrs(tensor([1,1]),tensor([2,2]),.99,torch.tensor([False,True]),torch.tensor([True,True])),tensor([.98,-1]))
        c=TwistConfig(**ARCHIVE['config'])
        from dataclasses import replace
        env=TransportEnv(replace(c,duration=.2),1,'cpu',ARCHIVE['region'],Reward(),auto_reset=True)
        try:
            before=env.observation().cpu().numpy()
            self.assertEqual(before.shape,(1,89))
            action=np.array([[-1,0,0,0,0]])
            _,r0,_,_=env.step(action)
            obs,r1,done,infos=env.step(action)
            self.assertTrue(done[0])
            info=infos[0]
            self.assertEqual(info['reason'],'timeout')
            self.assertNotEqual(info['terminal_observation'][38],obs[0,38])
            self.assertAlmostEqual(info['episode']['r'],float(r0[0]+r1[0]),places=5)
            self.assertAlmostEqual(sum(info['reward_components'].values()),float(r1[0]),places=5)
        finally:
            env.close()


if __name__=='__main__':
    unittest.main()

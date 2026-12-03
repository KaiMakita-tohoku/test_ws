"""Witnesses called by the existing CUDA equivalence test, not a second suite."""
import numpy as np
import torch
from .rl.planar_grasp.twist_arm import Quintic
from .rl.gpu_certificate import DeviceArmCertifier
from .manipulator_environment import motion_collisions

TOLERANCES={'pose':1e-9,'velocity':1e-9,'time':1e-12,'q':1e-8,'qd':1e-8,'qdd':1e-8,
            'object_xy':1e-9,'object_yaw':1e-9,'observation':2e-6,'reward':2e-6}
TOLERANCE_REASON='Physical tensors are float64; 1e-9 m/rad and 1e-8 joint derivative tolerances cover arithmetic ordering. Observation/reward float32 allow 2e-6 absolute rounding error. Discrete outcomes are exact, no relaxed geometric audit.'

def compare_witnesses(cpu,gpu):
    arm=cpu.references[0].arm
    safe=Quintic(np.zeros(3),np.zeros(3),np.zeros(3),np.array([.1,0.,0.]),2.)
    unsafe=Quintic(np.zeros(3),np.zeros(3),np.zeros(3),np.array([5.,10.,10.]),.1)
    plans=[safe,unsafe];cpu_cert=[bool(arm.certify(p)[0]) for p in plans]
    certifier=gpu.arm_certifier or DeviceArmCertifier(gpu.references[0].arm,'cpu',compile_checks=False)
    device_cert=certifier.certify_many(plans)[0].tolist()
    relative=np.array([[.15,0.],[0.,0.],[0.,.08],[.03,.05]])
    angles=np.full(len(relative),np.pi/2);g=gpu.geometry
    sensor_cpu=[cpu.references[0].gripper.sensor(r,a)[0] for r,a in zip(relative,angles)]
    sensor_gpu=g.sensor(g.tensor(relative),g.tensor(angles),g.tensor(np.full(len(relative),gpu.c.opening))).cpu().tolist()
    poses=np.array([[-1.,-1.,0.],gpu.c.table_pose],float)
    gpu_contact=g.collision(g.tensor(poses),g.tensor(np.zeros((2,2))),g.tensor(np.full(2,gpu.c.arm_dt))).any(-1).cpu().tolist()
    ref=cpu.references[0];cpu_contact=[]
    for pose in poses:
        ref.drive.reset(pose);ref.sync()
        cpu_contact.append(bool(motion_collisions(ref.robot,ref.drive,ref.scene,0.,0.,cpu.c.arm_dt,max_translation=.01,max_rotation=.01)['collision']))
    return {'certification_cpu':cpu_cert,'certification_gpu':device_cert,'certification_match':cpu_cert==device_cert,'certificate_expected_cases':cpu_cert==[True,False],
       'sensor_cpu':sensor_cpu,'sensor_gpu':sensor_gpu,'body_contact_cpu':cpu_contact,'body_contact_gpu':gpu_contact,
       'contact_match':sensor_cpu==sensor_gpu and cpu_contact==gpu_contact,'contact_expected_cases':cpu_contact==[False,True] and any(sensor_cpu) and not all(sensor_cpu),'tolerances':TOLERANCES,'tolerance_reason':TOLERANCE_REASON}

"""python spec.py    what the model files say and where they differ -> results/spec.json (nothing is changed in urdf_zentai)"""
import json
import math
import xml.etree.ElementTree as ET

import torch

from model import ARM, HERE, SLIDES, Robot


def main():
    r = Robot('cpu', torch.float64)
    u, m = (ET.parse(r.dir / f).getroot() for f in ('urdf/urdf_zentai.urdf', 'mujoco/urdf_zentai.xml'))
    mj, act = {j.get('name'): j for j in m.iter('joint') if j.get('name')}, {a.get('name'): a for a in m.find('actuator')}
    motors, spec = json.load(open(r.dir / 'config/arm_motors.json')) | {k: v['model'] for k, v in json.load(open(r.dir / 'config/mobility_motors.json')).items()}, json.load(open(r.dir / 'config/arm_motor_specs.json'))
    rows = []
    for n in (*SLIDES, 'Left_Wheel', *ARM, 'Elbow_Motor_1', 'Elbow_Motor_2', 'Gripper_Robate', 'Finger_1', 'Caster_Roll'):
        j, g = r.joints[n], mj.get(n)
        o = spec[motors[n]]['output'] if n in motors else {}
        k = .06 if n in SLIDES else 1.
        rows.append(dict(joint=n, type=j['type'], urdf_range=[j['limit'].get('lower'), j['limit'].get('upper')], mjcf_range=g.get('range') if g is not None else None, mjcf_control=act[n].get('ctrlrange') if n in act else None, urdf_speed=j['limit'].get('velocity'), urdf_effort=j['limit'].get('effort'), mjcf_force=act[n].get('forcerange') if n in act else None,
                         motor=motors.get(n), motor_rated_speed=round(o['rated_speed'] * k, 2) if o else None, motor_no_load_speed=round(o['no_load_speed'] * k, 2) if o else None, motor_rated_torque=round(o['rated_torque'] / k, 1) if o else None, motor_peak_torque=round(o['peak_torque'] / k, 1) if o else None))
    mass = {l.get('name'): float(l.find('inertial/mass').get('value')) for l in u.findall('link')}
    mm = {b.get('name'): float(b.find('inertial').get('mass')) for b in m.iter('body') if b.find('inertial') is not None}
    s = torch.linspace(0, .252, 7, dtype=torch.float64)[:, None].expand(-1, 2)
    h, p, _ = r.attitude(s)
    top = max(.252 - 0, 0)
    _, _, roll = r.attitude(torch.tensor([[.1, .2]], dtype=torch.float64))
    P = r.link_poses(torch.zeros(1, 5, dtype=torch.float64))
    where = lambda l: [round(float(x), 4) for x in P[l][0, :3, 3]]
    C = r.C
    out = dict(model=str(r.dir), links=len(r.links), joints=len(r.joints), joint_table=rows,
               arm=dict(shoulder_axis_xyz=[round(float(x), 4) for x in C[0][:3, 3] + C[1][:3, 3]], upper_arm=round(float(C[2][2, 3]), 4), elbow_to_gripper_axis=round(float(C[3][2, 3] + C[4][2, 3]), 4), gripper_axis_to_tcp=round(float(C[4][0, 3] - r.end[2, 3]), 4), tcp_in_gripper_base=r.set['tcp']['xyz'], beam_in_gripper_base=[.12, 0, 0]),
               base=dict(wheel_radius=round(r.wheel_r, 4), track=round(r.track, 4), caster_radius=round(r.caster_r, 4), caster_pivot=where('Caster_Roll_Link'), slide_direction=[round(float(x), 4) for x in r.axle1[0]], level_slide=None),
               slides=[dict(both=round(float(a[0]), 3), base_link_height=round(float(b), 4), pitch_deg=round(math.degrees(float(c)), 2)) for a, b, c in zip(s, h, p)], roll_deg_for_10_cm_difference=round(math.degrees(float(roll)), 2),
               sensors=dict(lidar=where('Livox_Mid360_Link'), camera_in_base_at_zero=where('Camera_Link')), mass=dict(urdf=round(sum(mass.values()), 3), mjcf=round(sum(mm.values()), 3), largest_difference=max(abs(mass[k] - mm.get(k, mass[k])) for k in mass)))
    lo, hi = 0., .252
    for _ in range(50):
        x = (lo + hi) / 2
        q = float(r.attitude(torch.tensor([[x, x]], dtype=torch.float64))[1])
        lo, hi = (x, hi) if q > 0 else (lo, x)
    out['base']['level_slide'] = round(x, 4)
    json.dump(out, open(HERE / 'results/spec.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'joint_table'}, indent=1))
    for q in rows:
        print(q)


if __name__ == '__main__':
    main()

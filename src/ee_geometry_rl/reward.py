"""`yaw`: jerk of yaw and pitch together, with the weight and the largest cost that yaw had alone (level motions: the same number as before).
Reward of one motion: physics (grasp, no stop, table, pushed) and simple costs of the plan. The costs count for failures too, over the whole plan: nothing is saved by failing early."""
import torch

from . import config as K

PENALTIES = ('rear', 'deep', 'back', 'jerk', 'yaw', 'time', 'table', 'pushed')


def reward(j, plan, geo):
    """j: judge5 (physics), plan: trajectory.plans, geo: geometry.costs. -> total [N], parts."""
    W, got, seconds = K.W, j['held_after'].float(), plan['ticks'] * K.DT
    sat = lambda x, k: -W[k] * x / (x + W[k + '_half'])
    part = dict(grasp=W['grasp'] * got, flow=W['flow'] * got * (j['slowest'] / W['flow_full']).clamp(0, 1) * (j['turn'] <= 90),
                rear=sat(geo['rear'], 'rear'), deep=sat(geo['deep'], 'deep'), back=sat(geo['back_approach'] + geo['back_grasp'], 'back'), jerk=sat(j['jerk'], 'jerk'), yaw=sat(j['jerk_yaw'] + j.get('jerk_pitch', 0.), 'yaw'), time=-W['time'] * seconds,
                table=-W['table'] * ((j['why'] == 1) | (j['contact'] > 2.)), pushed=-W['pushed'] * (j['why'] == 2))
    part = {k: torch.where(plan['fine'], v.float(), 0.) for k, v in part.items()} | dict(not_allowed=torch.where(plan['fine'], 0., K.WORST))
    return sum(part.values()), part

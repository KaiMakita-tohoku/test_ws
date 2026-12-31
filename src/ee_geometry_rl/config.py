"""All numbers of the new line in one place. Weights and distances of the geometry are provisional."""
from . import HERE, OLD

DEV = 'cuda:0'
DT = .01                                                                     # s, samples of a plan
LONGEST = 16.                                                                # s, a longer plan is not run

# trajectory.py
BETA = 90.                                                                   # deg: yaw = direction of travel + BETA * number, at via states
GRASP = 90.                                                                  # deg: yaw of the grasp = direction last place -> object + GRASP * number
STILL = .05                                                                  # m/s: slower starts get a short piece straight ahead
LEAVING = 'free'                                                             # relative: yaw behind the grasp as at the via states.  free: from the yaw of the grasp, as in motion.py
EXIT = 'task'                                                                # task: the disc given by the task.  free: direction chosen by the policy
SPLINE = 'one'                                                               # one: accelerations at the knots from the whole curve (jerk continuous).  cut: acceleration 0 at the grasp, approach and leaving are curves of their own that share the state of the grasp (C2; the jerk may jump there)
PITCH = 0                                                                    # 1: pitch is a part of the action (g3).  0: always level (all models until g2)
PITCH_WAY, PITCH_GRASP = (-30., 30.), (0., 5.)                               # deg, > 0: finger tips down; at via states and exit; at the grasp (friction grasps from 0.75 m/s on lose above 5 deg: ee_whole_body/results/pitch_grasp.json)
PITCH_HOLD = (.25, .55)                                                      # s before / behind the planned grasp in which the pitch stands still: 0.1 % of the beams of g2 came earlier than 0.22 s before it, 0.1 % of the holds later than 0.51 s behind it
OUT = .5                                                                     # m outside of the board, where a free exit is passed

# geometry.py
NORMAL = 'smooth'                                                            # outward normal inside of the board: smooth (blended, vanishes midway between two edges) or nearest (unit normal of the nearest edge)
NEAR, SPARE, BLEND = .5, .05, .03                                            # m: rear counts closer than this to the board; depth allowed beyond the object; blending of the edges inside of the board

# reward.py
W = dict(grasp=1.1, flow=.5, flow_full=.5, rear=.40, rear_half=1., deep=.20, deep_half=1., back=.10, back_half=.5, jerk=.10, jerk_half=50., yaw=.05, yaw_half=25., time=.01, table=.3, pushed=.2)
WORST = -(W['rear'] + W['deep'] + W['back'] + W['jerk'] + W['yaw'] + W['time'] * LONGEST + W['table'] + W['pushed'])      # a plan outside of the limits: as bad as the worst that can be run

# train.py
STARTS, GROUP = 512, 8
PPO = dict(lr=3e-4, clip=.2, kl_stop=.1, entropy=1e-3, entropy_choice=.02)
SEED = 0
CACHE, RESULTS, OLD_CACHE = HERE / 'cache', HERE / 'results', OLD / 'cache'      # OLD_CACHE: starts and stored motions of src/ee_motion (not in git)


# ------------------------------------------------------------------ a model belongs to the way its numbers are read
FORM = ('BETA', 'GRASP', 'STILL', 'LEAVING', 'EXIT', 'OUT', 'SPLINE', 'LONGEST', 'PITCH', 'PITCH_WAY', 'PITCH_GRASP', 'PITCH_HOLD')
LEVEL = {k: globals()[k] for k in FORM if k.startswith('PITCH')}             # models saved before there was a pitch


def form():
    """What turns numbers into a motion, as it is set now: saved with every model."""
    return {k: globals()[k] for k in FORM}


def restore(z, run):
    """Sets it as it was for the model z of `run`. Models saved before (check, g1): from results/<run>/config.json; what is missing there did not exist yet: one curve."""
    import json
    f = z.get('form') or {'SPLINE': 'one', **{k: v for k, v in json.load(open(RESULTS / run / 'config.json')).items() if k in FORM}}
    f = LEVEL | {k: tuple(v) if isinstance(v, list) else v for k, v in f.items()}
    assert set(f) == set(FORM), (run, set(FORM) ^ set(f))
    globals().update(f)
    return f

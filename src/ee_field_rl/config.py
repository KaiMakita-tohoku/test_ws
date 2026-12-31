"""What V0, V1 and V2 are. The form (what turns numbers into a motion) and the weight of the field are saved with every model."""
import json

from ee_geometry_rl import config as K

from . import HERE

DEV, DT = K.DEV, K.DT
GRIP = 'v040'                                                                # ee_grasp_field/sim.py: 0.40 m/s, 1.3 N m, 1000 Hz physics, 100 Hz control and beam, 1 tick of delay, as in the search. 'old': gripper of g1 .. g3
G2 = dict(BETA=90., GRASP=90., STILL=.05, LEAVING='free', EXIT='task', SPLINE='cut', PITCH=0)      # settings of ee_geometry_rl that all variants share

LEVEL = dict(ALPHA=0.,                                                       # deg: direction of travel at the grasp = yaw + ALPHA * number
             AIM=0.,                                                         # m: usual aim beside the object, AIM * sin(alpha), to the left of the direction of travel
             ACROSS=None,                                                    # m: learned correction of the aim, ACROSS * number.  None: the free room of the fingers, as in g2
             FAST=(.2, .75),                                                 # m/s at the grasp
             PITCH=None,                                                     # deg at the grasp (> 0: finger tips down); level at all other knots.  None: level everywhere
             CLEAR=None,                                                     # m between the lowest point of the open gripper and the board at the grasp.  None: height of g2 (from 11 mm up to 12 mm below the top of the object)
             VZ=0., FLAT=0)                                                  # only for the comparison of vertical motions: m/s at the grasp; 1: height stands still around the grasp
FREE = dict(ALPHA=50., AIM=.042, ACROSS=.010, FAST=(.2, 1.5), PITCH=(0., 30.), CLEAR=(.003, .020), VZ=0., FLAT=0)
VARIANTS = dict(V0=dict(form=LEVEL, field=0.), V1=dict(form=FREE, field=0.), V2=dict(form=FREE, field=.05))
BEFORE, BEHIND = (.05, .040), (.25, .030)                                    # s, m: pitch stands still from a + b / v before to a + b / v behind the planned grasp. From the times beam .. fingers still of the search (99.9 %) and +-15 mm along the way
GAP = 0                                                                      # ticks: breaks of the hold up to this length do not count.  0: judgement of g1 .. g3.  3 is proposed: with the new gripper the contact force is missing for 10 .. 30 ms now and then although the object stays in the hand (check.json, held_and_lost_later)
WANT = .9                                                                    # the field costs nothing from here on
CACHE, RESULTS = HERE / 'cache', HERE / 'results'


def setup():
    """The shared code of ee_geometry_rl reads its settings from its own module."""
    for k, v in G2.items():
        setattr(K, k, v)


def load_form(z):
    f = json.loads(json.dumps(z['form']))
    return {k: tuple(v) if isinstance(v, list) else v for k, v in f.items()}


setup()

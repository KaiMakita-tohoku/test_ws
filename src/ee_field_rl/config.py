"""What V0, V1 and V2 are. The form (what turns numbers into a motion) and the weight of the field are saved with every model."""
import json

from ee_geometry_rl import config as K

from . import HERE

DEV, DT = K.DEV, K.DT
GRIP = 'v040_400hz'                                                          # what the trainings use: `v040` with 400 Hz physics (verify.json: the same grasps as 1000 Hz, no misjudged holds, 2.3 times as fast)
FINE = 'v040'                                                                # ee_grasp_field/sim.py: 0.40 m/s, 1.3 N m, 1000 Hz physics, 100 Hz control and beam, 1 tick of delay, as in the search. 'old': gripper of g1 .. g3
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
# What V3 .. V5 add to V1, one thing each; a key that is missing means `as V1`.
#   place   shares of the places of the object (place.py): E0 as drawn, E1 0 mm, E2 5 mm, E3 5 .. 20 mm between the object and the edge
#   flow    'exit': `flow` of g2 is replaced by leave.flow, which looks until the exit is reached.   Missing: until 0.5 s after the fingers rest
#   short   weight of shortcut.cost (ways), which takes the place of `deep` of g2 (a time, weight 0.2)
#   sense   number of rays: observation of sense.py instead of trajectory.observe
#   ready   False: must not be trained
EDGE = dict(E0=.5, E1=.1, E2=.1, E3=.3)                                     # the user's decision, 2027-01-01
VARIANTS |= dict(V3=dict(form=FREE, field=0., place=EDGE), V4=dict(form=FREE, field=0., place=EDGE, flow='exit'), V5=dict(form=FREE, field=0., place=EDGE, flow='exit', short=.4, ready=False))
# V6, V7: V4 with the leaving drawn in a simpler way (form key LEAVE; missing: knot and slowness as in V1 .. V5). Nothing else differs.
#   'quick'   both pieces behind the grasp take the shortest time of motion.build, no slowness 1 .. 1.3        'single'  besides no via state: one piece from the grasp to the exit
VARIANTS |= dict(V6=dict(form=FREE | dict(LEAVE='quick'), field=0., place=EDGE, flow='exit'), V7=dict(form=FREE | dict(LEAVE='single'), field=0., place=EDGE, flow='exit'))
# V8: V7 with the cost of ways (shortcut.py) in the place of `deep`.   whole   True: every stretch, depth before the grasp too. Nothing else differs from V7
VARIANTS |= dict(V8=dict(form=FREE | dict(LEAVE='single'), field=0., place=EDGE, flow='exit', short=.2, whole=True, ready=True))      # short: .4 failed the check on stored motions, .2 was chosen after that (ee_field_n3.md, 5 to 8). the second check (chapter 10) was passed
BEFORE, BEHIND = (.05, .040), (.25, .030)                                    # s, m: pitch stands still from a + b / v before to a + b / v behind the planned grasp. From the times beam .. fingers still of the search (99.9 %) and +-15 mm along the way
HOLD = dict(press='last', gap_ms=0)                                          # what counts as holding on (train.held). This one: the judgement of g1 .. g3; with 400 Hz and near lanes it misjudged none of 3,090 (verify.json)
HOLD_ALSO = dict(press=.5, gap_ms=0)                                         # counted besides, never paid: both fingers press for half of the 10 ms
SPACING = 1.                                                                 # m between the environments: 8,192 lanes within +-45 m of the origin (4 m: +-180 m, coarse 32 bit places, slipping, breaks of the contact)
EVALUATION = dict(starts='starts_T.pt', whole='B-F', forward=[.1, .05, .2, .3], main='grasp + no stop + whole body')      # evaluate.py, whole_report.py
SPEEDS = (.2, .3, .5, .75, 1.)                                               # m/s: grasps whose slowest speed around the grasp is not below
KEEP = dict(every=5, failed=6, usual=3, odd=3)                               # time series kept of a round: motions of each kind and variant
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

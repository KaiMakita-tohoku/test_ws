"""Gripper-local approach geometry and clearance gates."""

MODES=('R8c','R9a','R9b_distance_07','R9b_entry_07','R9b_distance_12','R9b_entry_12',
       'R9c_distance_07','R9c_entry_07','R9c_distance_12','R9c_entry_12')


def bounds(config):
    # The half-diagonal bounds the object's projection for any yaw.
    radius=(config.object_size[0]**2+config.object_size[1]**2)**.5/2
    half_depth=config.finger_length/2-radius
    half_width=config.opening/2-radius
    if min(half_depth,half_width)<=0:
        raise ValueError('Catalog object does not fit the nominal open gripper at arbitrary yaw')
    return -half_depth,half_depth,half_width


def grasp_distance(relative,limits):
    x,y=relative.unbind(-1)
    lower,upper,width=limits
    longitudinal=(x-upper).clamp_min(0)+1.5*(lower-x).clamp_min(0)
    lateral=(y.abs()-width).clamp_min(0)
    return (longitudinal.square()+2*lateral.square()).sqrt()


def gate_values(distance,previous,margins):
    ratio=(distance[:,None]/margins).clamp(0,1)
    deteriorating=(previous-distance>.0002)[:,None]
    entry=ratio.where(deteriorating,1.)
    return ratio,entry


V10_MODES=tuple(f'R10_{metric}_{rule}' for metric in ('ee','grasp')
                for rule in ('record_signed','signed','record_positive'))
V10_REFERENCE='R9c_entry_07'


def progress_parts(previous,best,current):
    change=previous-current
    novel=(best-current).clamp_min(0)
    return novel,change.clamp_max(0),change.clamp_min(0)-novel

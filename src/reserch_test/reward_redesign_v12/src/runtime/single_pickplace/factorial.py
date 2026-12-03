"""Four independent initializations, with one factor changed on each edge."""
from .design import settings

CONDITIONS={
    'V12-A':('R11_grasp_control_0_0',0),
    'V12-B':('R11_grasp_control_0_0',4),
    'V12-C':('R11_grasp_b_0.2_0.5',0),
    'V12-D':('R11_grasp_b_0.2_0.5',4),
}
EDGES=(('V12-A','V12-B'),('V12-C','V12-D'),('V12-A','V12-C'),('V12-B','V12-D'))

def condition(name):
    label,frequency=CONDITIONS[name]
    gamma,reward=settings(label)
    return gamma,reward,frequency

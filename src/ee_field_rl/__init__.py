"""Motions of the gripper that use the whole field of grasps instead of one pose: V0, V1, V2 (knowledge/tasks/ee_field_rl.md). Run from src/:  python -m ee_field_rl.X
Nothing of src/ee_geometry_rl (g1, g2, g3) is changed; its curves, costs, reward, PPO and judgement are used as they are."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ['EE_SIM_EVENTS'] = str(HERE / 'cache/sim_events.jsonl')
os.environ.setdefault('EE_SIM_RESTARTS', '5')                                # a failed self check ends the process (code 3): it cannot start itself again as a module
import ee_grasp_field  # noqa: E402,F401  (paths of the older modules)
import ee_geometry_rl  # noqa: E402,F401

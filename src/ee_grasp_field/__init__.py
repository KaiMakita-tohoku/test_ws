"""Where can the gripper grasp, and where can the whole robot be there? (knowledge/tasks/ee_grasp_field.md) No learning. Run from src/: python -m ee_grasp_field.X"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD, WHOLE = HERE.parent / 'ee_motion', HERE.parent / 'ee_whole_body'
for p in (OLD, HERE.parent / 'ee_trajectory_far'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault('EE_SIM_EVENTS', str(HERE / 'cache/sim_events.jsonl'))
import pose  # noqa: E402,F401  (paths of the older modules)

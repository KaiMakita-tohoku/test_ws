"""Can the whole robot follow, with wheels, motors and gravity, what the kinematic search found? (knowledge/tasks/ee_whole_body.md). No learning. Run from src/: python -m ee_whole_body.track .."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD, REACH, GEO = HERE.parent / 'ee_motion', HERE.parent / 'ee_reachability', HERE.parent / 'ee_geometry_rl'
for p in (OLD, HERE.parent / 'ee_trajectory_far'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import pose  # noqa: E402,F401  (paths of the older modules)

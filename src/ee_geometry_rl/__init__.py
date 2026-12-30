"""Motions of the gripper that a whole mobile manipulator can follow easily, learned with simple geometry and physics only (knowledge/tasks/ee_geometry_rl.md).

A package, because the simulator modules import their own `config`, `trajectory`, `evaluate`. Run from src/:  python -m ee_geometry_rl.train ..
Reused from src/ee_motion: motion.py (quintic curves), train5.World and judge5.py (physics, judgement), actor5.py (observation, one Gaussian, PPO). No trained weights."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'ee_motion'
if str(OLD) not in sys.path:
    sys.path.insert(0, str(OLD))

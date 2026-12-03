#!/usr/bin/env python3
"""Control zentai3 with joint sliders and a MuJoCo view, or run headlessly."""
import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np


class JointControls:
    """Position targets for independent actuators; dependent joints stay passive."""
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.rates = np.array([
            0.15 if model.jnt_type[model.actuator_trnid[i, 0]] == mujoco.mjtJoint.mjJNT_SLIDE
            else 1.0 for i in range(model.nu)])
        for actuator_id in range(model.nu):
            name = model.actuator(actuator_id).name
            try:
                limits = model.numeric('motor_limits_' + name).data
            except KeyError:
                continue
            self.rates[actuator_id] = min(self.rates[actuator_id], limits[1])
        self.reset()

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self.targets = self.data.ctrl.copy()
        self.applied = self.targets.copy()

    def sliders(self):
        for actuator_id in range(self.model.nu):
            joint_id = self.model.actuator_trnid[actuator_id, 0]
            name = self.model.joint(joint_id).name
            slide = self.model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_SLIDE
            factor = 1.0 if slide else 180.0 / math.pi
            lower, upper = self.model.actuator_ctrlrange[actuator_id] * factor
            yield actuator_id, name, 'm' if slide else 'deg', factor, lower, upper

    def set_target(self, actuator_id, displayed_value, factor):
        lower, upper = self.model.actuator_ctrlrange[actuator_id]
        self.targets[actuator_id] = min(upper, max(lower, float(displayed_value) / factor))

    def advance(self, steps):
        change = self.rates * self.model.opt.timestep
        for _ in range(steps):
            self.applied += np.clip(self.targets - self.applied, -change, change)
            self.data.ctrl[:] = self.applied
            mujoco.mj_step(self.model, self.data)

    def joint_value(self, name):
        return self.data.qpos[self.model.joint(name).qposadr[0]]


def run_gui(model, data):
    import tkinter as tk
    from tkinter import ttk
    from mujoco import viewer

    controls = JointControls(model, data)
    root = tk.Tk()
    root.title('zentai3 - MuJoCo Joint control')
    root.protocol('WM_DELETE_WINDOW', root.quit)
    scales = {}
    panel = ttk.Frame(root, padding=10)
    panel.pack(fill=tk.BOTH, expand=True)
    for actuator_id, name, unit, factor, lower, upper in controls.sliders():
        scale = tk.Scale(panel, label=f'{name} ({unit})', orient=tk.HORIZONTAL,
                         from_=lower, to=upper, resolution=0.0001 if unit == 'm' else 0.1,
                         length=460, command=lambda value, a=actuator_id, f=factor:
                         controls.set_target(a, value, f))
        scale.set(controls.targets[actuator_id] * factor)
        scale.pack(fill=tk.X)
        scales[actuator_id] = (scale, factor)
    readout = tk.StringVar()
    ttk.Label(panel, textvariable=readout).pack(pady=6)
    paused = tk.BooleanVar(value=False)
    ttk.Checkbutton(panel, text='Pause', variable=paused).pack()
    handle = None
    last_tick = time.monotonic()
    remainder = 0.0

    def reset():
        nonlocal last_tick, remainder
        with handle.lock():
            controls.reset()
            for actuator_id, (scale, factor) in scales.items():
                scale.set(controls.targets[actuator_id] * factor)
        last_tick, remainder = time.monotonic(), 0.0

    ttk.Button(panel, text='Reset to initial pose', command=reset).pack(pady=6)

    def tick():
        nonlocal last_tick, remainder
        if not handle.is_running():
            root.quit()
            return
        now = time.monotonic()
        elapsed, last_tick = min(now - last_tick, 0.05), now
        with handle.lock():
            if not paused.get():
                remainder += elapsed
                steps = int(remainder / model.opt.timestep)
                remainder -= steps * model.opt.timestep
                controls.advance(steps)
            else:
                remainder = 0.0
            readout.set(
                f'Elbow Bend: {math.degrees(controls.joint_value("Elbow_Bend")):.1f} deg / '
                f'Twist: {math.degrees(controls.joint_value("Elbow_Twist")):.1f} deg\n'
                f'Finger_1: {controls.joint_value("Finger_1") * 1000:.2f} mm / '
                f'Finger_2: {controls.joint_value("Finger_2") * 1000:.2f} mm')
        handle.sync()
        root.after(15, tick)

    try:
        with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as handle:
            with handle.lock():
                handle.cam.lookat[:] = [-0.14, 0, 0.65 + model.body('base_link').pos[2]]
                handle.cam.distance = 2.1
                handle.cam.azimuth = 135
                handle.cam.elevation = -18
            root.after(0, tick)
            root.mainloop()
    finally:
        root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = parser.add_mutually_exclusive_group()
    base.add_argument('--floating', dest='floating', action='store_true',
                      help='Use a freely moving mobile base (default)')
    base.add_argument('--fixed', dest='floating', action='store_false',
                      help='Fix the base for isolated joint checks')
    parser.set_defaults(floating=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--duration', type=float, default=2.0, help='Headless simulation duration in seconds')
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[1]
    if not (package / 'mujoco').is_dir():
        from ament_index_python.packages import get_package_share_directory
        package = Path(get_package_share_directory('zentai3'))
    path = args.model or package / 'mujoco' / ('zentai3_floating.xml' if args.floating else 'zentai3.xml')
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    if args.headless:
        if args.duration <= 0:
            parser.error('--duration must be positive')
        for _ in range(round(args.duration / model.opt.timestep)):
            mujoco.mj_step(model, data)
        import numpy as np
        if not np.isfinite(data.qpos).all() or data.warning.number.any():
            raise RuntimeError('Simulation produced a numerical warning or non-finite state')
        print(f'{path.name}: {data.time:.3f} s, {model.njnt} joints, '
              f'{model.nu} actuators; no numerical warnings')
    else:
        run_gui(model, data)


if __name__ == '__main__':
    main()

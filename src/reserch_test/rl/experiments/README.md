# Active task configurations

- `t1.json`: line merging, minimum speed 0.15 m/s.
- `t2.json`: first forward passage, minimum speed 0.35 m/s.

Other JSON files are compatibility redirects, resolved by `rl.configs.load_config`.
The complete historical settings are in `../../archive/task1_d/experiments/`.
Existing run directories keep their own full `experiment.json`.
Do not use raw `json.loads` on redirect files as though they were full settings.

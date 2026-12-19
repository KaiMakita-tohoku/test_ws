# Active task configurations

- `t1.json`: line merging, minimum speed 0.15 m/s.
- `t2.json`: first forward passage, minimum speed 0.35 m/s.

Other JSON files are compatibility redirects, resolved by `rl.configs.load_config`.
The complete historical settings were in `../../archive/task1_d/experiments/` (deleted 2026-12-19; available in the git history at commit 055ca907).
Existing run directories keep their own full `experiment.json`.
Do not use raw `json.loads` on redirect files as though they were full settings.

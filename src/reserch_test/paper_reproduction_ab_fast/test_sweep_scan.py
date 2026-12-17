"""FingerSweep.audit: original per-tick recurrence vs lookup-table scan, bitwise.

Usage: python test_sweep_scan.py NOTEBOOK [device] [lanes] [batches]
Random relative object motions near the fingers, random entry/departing/active flags and
openings, including motions that need more ticks than the sweep allows (overflow).
"""
import json, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_graph_step import load


def main():
    notebook = sys.argv[1]
    device = sys.argv[2] if len(sys.argv) > 2 else 'cuda:0'
    lanes = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
    batches = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    ref, new = load(notebook, device, patched=False), load(notebook, device)
    template = torch.zeros(lanes, dtype=torch.float64, device=device)
    a, b = ref['FingerSweep'](template, ref['cfg']), new['FingerSweep'](template, new['cfg'])
    c = ref['cfg']
    g = torch.Generator(device=device).manual_seed(0)
    u = lambda *s: torch.rand(s, generator=g, device=device, dtype=torch.float64)
    totals = torch.zeros(6, dtype=torch.long, device=device)
    for batch in range(batches):
        # Old pose around the finger tips; step sizes from tiny to beyond the tick limit.
        old = (u(lanes, 2) * 2 - 1) * torch.tensor((c.finger_length, c.opening), device=device, dtype=torch.float64)
        scale = torch.tensor((1e-3, 1e-2, 3e-2, .1, .3), device=device, dtype=torch.float64)[batch % 5]
        new_pos = old + (u(lanes, 2) * 2 - 1) * scale
        old_yaw = (u(lanes) * 2 - 1) * torch.pi
        new_yaw = old_yaw + (u(lanes) * 2 - 1) * scale * 5
        opening = u(lanes) * c.opening
        entry, departing, active = u(lanes) < .3, u(lanes) < .3, u(lanes) < .9
        out_a = a.audit(old, old_yaw, new_pos, new_yaw, opening, entry, departing, active)
        out_b = b.audit(old, old_yaw, new_pos, new_yaw, opening, entry, departing, active)
        for name, x, y in zip(('entry', 'departing', 'failed', 'overflow'), out_a, out_b):
            if not torch.equal(x, y):
                raise AssertionError(f'batch {batch}: {name} differs in {int((x != y).sum())} lanes')
        e, d, f, o = out_a
        totals += torch.stack((e.sum(), d.sum(), f.sum(), o.sum(), (e & ~entry).sum(), (entry & ~e).sum()))
    names = ('entry', 'departing', 'failed', 'overflow', 'new_entry', 'left_entry')
    print(json.dumps(dict(device=device, lanes=lanes * batches, bit_identical=True,
                          true_counts=dict(zip(names, totals.tolist()))), indent=1))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Check that UnifiedNN's HPO actually sweeps the learning rate.

WHY THIS EXISTS. On the vectorised path all K sub-models used to share the
first job's ``lr``, so an lr sweep stopped sweeping: every trial trained at the
same rate and their accuracies collapsed together. The symptom is measurable
without reading any code -- compare how far apart the trials land.

Reference numbers for E14 on a T4 (4-value lr sweep, 8 trials), taken from the
August campaign:

    sequential   spread 0.155   best trial 0.640
    unifiednn    spread 0.034   best trial 0.519    <- the bug

After the fix the spread should approach the sequential one. This script runs
one UnifiedNN group and reports the spread, so it can be compared against those
numbers directly.

Needs a GPU. Usage:
    python -m scripts.smoke_hpo_lr_sweep --exp E14
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
from pathlib import Path

RUNS = Path("runs")
# Measured on a T4 during the August campaign, before the fix.
BASELINE = {
    "E14": {
        "seq_spread": 0.155,
        "seq_best": 0.640,
        "buggy_spread": 0.034,
        "buggy_best": 0.519,
    },
    "E12": {
        "seq_spread": 0.150,
        "seq_best": 0.662,
        "buggy_spread": 0.041,
        "buggy_best": 0.579,
    },
}


def latest_group(exp: str) -> Path:
    dirs = sorted(RUNS.glob(f"{exp}/2026*"))
    if not dirs:
        raise SystemExit(f"no runs found under {RUNS / exp}")
    return dirs[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default="E14")
    ap.add_argument("--skip-run", action="store_true", help="only read the last run")
    args = ap.parse_args()

    if not args.skip_run:
        cmd = [
            "python",
            "-m",
            "core.cli",
            "--exp",
            args.exp,
            "--exec",
            "unifiednn",
            "--enable-vectorized-fwd",
            "--enable-streams",
            "--enable-fused-loss",
        ]
        print("running:", " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode != 0:
            return 1

    group = latest_group(args.exp)
    accs = {}
    for f in sorted(glob.glob(str(group / "*" / "metrics.json"))):
        with open(f) as fh:
            accs[Path(f).parent.name] = json.load(fh).get("final_val_acc")
    values = [a for a in accs.values() if a is not None]
    if len(values) < 2:
        raise SystemExit(f"not enough trials with accuracy in {group}")

    spread = max(values) - min(values)
    best = max(values)
    print(f"\ngroup: {group}   trials: {len(values)}")
    for job, a in accs.items():
        print(f"  {job:16s} {a:.4f}")
    print(f"\n  spread (max-min) : {spread:.4f}")
    print(f"  best trial       : {best:.4f}")

    ref = BASELINE.get(args.exp)
    if ref:
        print("\n  reference (T4, August campaign)")
        print(
            f"    sequential      spread {ref['seq_spread']:.3f}  best {ref['seq_best']:.3f}"
        )
        print(
            f"    unifiednn buggy spread {ref['buggy_spread']:.3f}  best {ref['buggy_best']:.3f}"
        )
        # Halfway between the buggy and the sequential spread is a generous bar:
        # the sweep is either happening or it is not, the gap is 4x.
        bar = (ref["buggy_spread"] + ref["seq_spread"]) / 2
        if spread >= bar:
            print(f"\n  OK: the sweep is sweeping ({spread:.3f} >= {bar:.3f})")
            return 0
        print(f"\n  STILL COLLAPSED: {spread:.3f} < {bar:.3f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

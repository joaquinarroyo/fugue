"""Simulate layout impact of executor-specific profiles.

Compares CURRENT profiles (single-process MemAvailable delta, uniform RAM model)
vs FUTURE profiles (N-process incremental profiler, two-value RAM model).

The two-value model separates:
  - ram_first_mb  : cold-cache cost of the 1st process (loads libs, triton cache, …)
  - ram_marginal_mb: warm-cache cost of each subsequent process (private mem only)

Estimation: N = 1 + floor((usable - first) / marginal)
vs uniform:  N =     floor(usable / ram_mb)

Fill in the _marginal fields in `future_profiles` after running:
    fugue profile --n 3
Then re-run `fugue simulate` to review dJ before committing the new profiles.

Runtime-measured constants (not hardcoded in production — update from experiment logs):
  CUDA_CTX_MB  : from "[HW] cuda_context_mb=X MB" printed by get_cuda_context_mb()
  RAY_HEAD     : from "[INFO]" delta printed by RayExecutor before/after ray.init()
"""

import argparse
import math
from collections.abc import Sequence

from core.executors import RayExecutor
from helpers.hardware import _WORKER_RAM_MB

AVAIL_RAM = 26500
FREE_VRAM = 15000
CPUS = 8

WORKER_RAM_MB = _WORKER_RAM_MB
RAY_WORKER = RayExecutor._RAY_WORKER_OVERHEAD_MB
RAM_SAFETY = 0.95
VRAM_SAFETY = 0.95

# Runtime-measured — no hardcoded value in production.
# Update before re-running:
#   CUDA_CTX_MB : get_cuda_context_mb() → "[HW] cuda_context_mb=X MB" in experiment logs
#   RAY_HEAD    : RayExecutor.execute() before/after ray.init() delta
CUDA_CTX_MB = 250
RAY_HEAD = 400

# ---------------------------------------------------------------------------
# Current profiles — from ram_profiles.json (single-process, uniform model)
# Matches the executor-specific MemAvailable measurements committed in:
#   add(registry): updated RAM profiles with Ray-actor measurements
# ---------------------------------------------------------------------------
current_profiles = {
    "resnet18__cifar10": {
        "vram_mb": 229,
        "ram_mb": 1286,
        "ram_mb_compiled": 1697,
        "ram_mb_ray": 1403,
        "ram_mb_ray_compiled": 1869,
    },
    "resnet50__cifar100": {
        "vram_mb": 446,
        "ram_mb": 1337,
        "ram_mb_compiled": 1810,
        "ram_mb_ray": 1433,
        "ram_mb_ray_compiled": 1904,
    },
    "mlp__cal_housing": {
        "vram_mb": 20,
        "ram_mb": 764,
        "ram_mb_compiled": 1115,
        "ram_mb_ray": 877,
        "ram_mb_ray_compiled": 1233,
    },
    "mobilenet_v3_small__cifar10": {
        "vram_mb": 97,
        "ram_mb": 1353,
        "ram_mb_compiled": 2229,
        "ram_mb_ray": 1353,
        "ram_mb_ray_compiled": 2339,
    },
    "resnet18__cifar100": {
        "vram_mb": 229,
        "ram_mb": 1127,
        "ram_mb_compiled": 1718,
        "ram_mb_ray": 1354,
        "ram_mb_ray_compiled": 1801,
    },
    "mobilenet_v3_small__cifar100": {
        "vram_mb": 71,
        "ram_mb": 1234,
        "ram_mb_compiled": 2183,
        "ram_mb_ray": 1476,
        "ram_mb_ray_compiled": 2183,
    },
    "resnet50__cifar10": {
        "vram_mb": 443,
        "ram_mb": 1277,
        "ram_mb_compiled": 1838,
        "ram_mb_ray": 1420,
        "ram_mb_ray_compiled": 1992,
    },
    "simplecnn__cifar10": {
        "vram_mb": 39,
        "ram_mb": 1124,
        "ram_mb_compiled": 1551,
        "ram_mb_ray": 1284,
        "ram_mb_ray_compiled": 1551,
    },
}

# ---------------------------------------------------------------------------
# Future profiles — N-process incremental profiler (two-value model).
# Measured with: fugue profile --n 3
# ram_mb / ram_mb_ray  = first-process (cold) cost
# ram_mb_marginal / …  = warm marginal (avg of procs 2..n)
#
# Note: when marginal >= first the estimator falls back to uniform (same as
# hardware.py). Several entries show marginal > first due to measurement
# noise; those rows will produce the same layout as current.
# ---------------------------------------------------------------------------
future_profiles = {
    # MPS: N-process sequential with _MemSampler + drop_caches.
    # Ray base: sequential, clamped to max(ray, mps) invariant.
    # Ray compiled: concurrent N-actor measurement, clamped to max(concurrent, mps_compiled).
    # ram_mb_ray_marginal_compiled: None — executor forces uniform for compiled Ray.
    "resnet18__cifar10": {
        "vram_mb": 223,
        "ram_mb": 1318,
        "ram_mb_marginal": 1286,
        "ram_mb_compiled": 1781,
        "ram_mb_marginal_compiled": 1733,
        "ram_mb_ray": 1318,
        "ram_mb_ray_marginal": 1286,
        "ram_mb_ray_compiled": 1781,
        "ram_mb_ray_marginal_compiled": None,
    },
    "resnet50__cifar100": {
        "vram_mb": 431,
        "ram_mb": 1362,
        "ram_mb_marginal": 1275,
        "ram_mb_compiled": 1955,
        "ram_mb_marginal_compiled": 1883,
        "ram_mb_ray": 1362,
        "ram_mb_ray_marginal": 1275,
        "ram_mb_ray_compiled": 1955,
        "ram_mb_ray_marginal_compiled": None,
    },
    "mlp__cal_housing": {
        "vram_mb": 20,
        "ram_mb": 810,
        "ram_mb_marginal": 838,
        "ram_mb_compiled": 1220,
        "ram_mb_marginal_compiled": 1172,
        "ram_mb_ray": 873,
        "ram_mb_ray_marginal": 838,
        "ram_mb_ray_compiled": 1230,
        "ram_mb_ray_marginal_compiled": None,
    },
    "mobilenet_v3_small__cifar10": {
        "vram_mb": 96,
        "ram_mb": 1237,
        "ram_mb_marginal": 1298,
        "ram_mb_compiled": 2257,
        "ram_mb_marginal_compiled": 2141,
        "ram_mb_ray": 1237,
        "ram_mb_ray_marginal": 1298,
        "ram_mb_ray_compiled": 2257,
        "ram_mb_ray_marginal_compiled": None,
    },
    "resnet18__cifar100": {
        "vram_mb": 224,
        "ram_mb": 1257,
        "ram_mb_marginal": 1220,
        "ram_mb_compiled": 1705,
        "ram_mb_marginal_compiled": 1688,
        "ram_mb_ray": 1257,
        "ram_mb_ray_marginal": 1220,
        "ram_mb_ray_compiled": 1705,
        "ram_mb_ray_marginal_compiled": None,
    },
    "mobilenet_v3_small__cifar100": {
        "vram_mb": 70,
        "ram_mb": 1270,
        "ram_mb_marginal": 1381,
        "ram_mb_compiled": 2322,
        "ram_mb_marginal_compiled": 2059,
        "ram_mb_ray": 1270,
        "ram_mb_ray_marginal": 1381,
        "ram_mb_ray_compiled": 2322,
        "ram_mb_ray_marginal_compiled": None,
    },
    "resnet50__cifar10": {
        "vram_mb": 428,
        "ram_mb": 1344,
        "ram_mb_marginal": 1339,
        "ram_mb_compiled": 1913,
        "ram_mb_marginal_compiled": 1866,
        "ram_mb_ray": 1344,
        "ram_mb_ray_marginal": 1339,
        "ram_mb_ray_compiled": 1913,
        "ram_mb_ray_marginal_compiled": None,
    },
    "simplecnn__cifar10": {
        "vram_mb": 39,
        "ram_mb": 1206,
        "ram_mb_marginal": 1171,
        "ram_mb_compiled": 1567,
        "ram_mb_marginal_compiled": 1545,
        "ram_mb_ray": 1206,
        "ram_mb_ray_marginal": 1171,
        "ram_mb_ray_compiled": 1599,
        "ram_mb_ray_marginal_compiled": None,
    },
}

experiments = [
    ("E01", "resnet18__cifar10", 3),
    ("E02", "resnet18__cifar10", 7),
    ("E03", "resnet50__cifar100", 2),
    ("E04", "resnet50__cifar100", 5),
    ("E05", "mlp__cal_housing", 5),
    ("E06", "mlp__cal_housing", 15),
    ("E07", "mobilenet_v3_small__cifar10", 3),
    ("E08", "resnet18__cifar100", 3),
    ("E09", "mobilenet_v3_small__cifar100", 5),
    ("E10", "resnet18__cifar10", 5),
    ("E11", "resnet50__cifar100", 5),
    ("E12", "resnet18__cifar10", 6),
    ("E13", "resnet50__cifar10", 6),
    ("E14", "simplecnn__cifar10", 8),
    ("E15", "mobilenet_v3_small__cifar100", 9),
]


def _estimate_uniform(vram_mb, ram_mb, num_workers, ray_overhead_mb):
    """Uniform model: every job pays ram_mb regardless of position."""
    eff_cores = 0.5 + 2 * max(num_workers, 0) * 0.25
    cpu_limit = max(1, math.floor((CPUS * 2) / eff_cores))
    usable_ram = (AVAIL_RAM - ray_overhead_mb) * RAM_SAFETY
    worker_oh = num_workers * 2 * WORKER_RAM_MB
    ram_limit = max(1, math.floor(usable_ram / (ram_mb + worker_oh)))
    usable_vram = FREE_VRAM * VRAM_SAFETY
    ctx = CUDA_CTX_MB if ray_overhead_mb > 0 else 0
    vram_limit = max(1, math.floor(usable_vram / (vram_mb + ctx)))
    return min(cpu_limit, ram_limit, vram_limit)


def _estimate_two_value(vram_mb, ram_first, ram_marginal, num_workers, ray_overhead_mb):
    """Two-value model: first job pays ram_first (cold), subsequent pay ram_marginal (warm).
    N = 1 + floor((usable - first_cost) / marginal_cost)
    Falls back to uniform model when marginal >= first (mirrors hardware.py logic).
    """
    if ram_marginal >= ram_first:
        return _estimate_uniform(vram_mb, ram_first, num_workers, ray_overhead_mb)
    eff_cores = 0.5 + 2 * max(num_workers, 0) * 0.25
    cpu_limit = max(1, math.floor((CPUS * 2) / eff_cores))
    usable_ram = (AVAIL_RAM - ray_overhead_mb) * RAM_SAFETY
    worker_oh = num_workers * 2 * WORKER_RAM_MB
    first_cost = ram_first + worker_oh
    marginal_cost = ram_marginal + worker_oh
    if usable_ram < first_cost:
        ram_limit = 1
    else:
        ram_limit = 1 + math.floor((usable_ram - first_cost) / marginal_cost)
    ram_limit = max(1, ram_limit)
    usable_vram = FREE_VRAM * VRAM_SAFETY
    ctx = CUDA_CTX_MB if ray_overhead_mb > 0 else 0
    vram_limit = max(1, math.floor(usable_vram / (vram_mb + ctx)))
    return min(cpu_limit, ram_limit, vram_limit)


def _optimize_uniform(vram_mb, ram_mb, ray_overhead_mb, max_jobs=None):
    best = {"jobs": 1, "workers": 0}
    for w in range(CPUS + 1):
        hw = _estimate_uniform(vram_mb, ram_mb, w, ray_overhead_mb)
        eff = min(max_jobs, hw) if max_jobs else hw
        if eff > best["jobs"] or (eff == best["jobs"] and w > best["workers"]):
            best = {"jobs": eff, "workers": w}
    return best


def _optimize_two_value(
    vram_mb, ram_first, ram_marginal, ray_overhead_mb, max_jobs=None
):
    best = {"jobs": 1, "workers": 0}
    for w in range(CPUS + 1):
        hw = _estimate_two_value(vram_mb, ram_first, ram_marginal, w, ray_overhead_mb)
        eff = min(max_jobs, hw) if max_jobs else hw
        if eff > best["jobs"] or (eff == best["jobs"] and w > best["workers"]):
            best = {"jobs": eff, "workers": w}
    return best


def _get_ram_current(profile, executor, compiled):
    """Pick the right RAM field from a current (uniform) profile."""
    if executor == "ray":
        if compiled:
            return profile.get(
                "ram_mb_ray_compiled", profile.get("ram_mb_compiled", profile["ram_mb"])
            )
        return profile.get("ram_mb_ray", profile["ram_mb"])
    if compiled:
        return profile.get("ram_mb_compiled", profile["ram_mb"])
    return profile["ram_mb"]


def _get_ram_future(profile, executor, compiled):
    """Return (ram_first, ram_marginal) from a future (two-value) profile.
    Returns (None, None) if not yet measured.
    """
    if executor == "ray":
        if compiled:
            first = profile.get("ram_mb_ray_compiled")
            marg = profile.get("ram_mb_ray_marginal_compiled")
        else:
            first = profile.get("ram_mb_ray")
            marg = profile.get("ram_mb_ray_marginal")
    else:
        if compiled:
            first = profile.get("ram_mb_compiled")
            marg = profile.get("ram_mb_marginal_compiled")
        else:
            first = profile.get("ram_mb")
            marg = profile.get("ram_mb_marginal")
    return first, marg


def _layout_current_ray(profile, K, compiled):
    ram = _get_ram_current(profile, "ray", compiled)
    vram = profile["vram_mb"]
    p1 = _optimize_uniform(vram, ram, RAY_HEAD)
    total_oh = RAY_HEAD + p1["jobs"] * RAY_WORKER
    return _optimize_uniform(vram, ram, total_oh, max_jobs=K)


def _layout_current_mps(profile, K, compiled):
    ram = _get_ram_current(profile, "mps", compiled)
    vram = profile["vram_mb"]
    return _optimize_uniform(vram, ram, 0, max_jobs=K)


def _layout_future_ray(profile, K, compiled):
    first, marg = _get_ram_future(profile, "ray", compiled)
    if first is None:
        return None
    vram = profile["vram_mb"]
    if marg is None:
        # Compiled Ray: uniform model (concurrent measurement, no marginal)
        p1 = _optimize_uniform(vram, first, RAY_HEAD)
        total_oh = RAY_HEAD + p1["jobs"] * RAY_WORKER
        return _optimize_uniform(vram, first, total_oh, max_jobs=K)
    p1 = _optimize_two_value(vram, first, marg, RAY_HEAD)
    total_oh = RAY_HEAD + p1["jobs"] * RAY_WORKER
    return _optimize_two_value(vram, first, marg, total_oh, max_jobs=K)


def _layout_future_mps(profile, K, compiled):
    first, marg = _get_ram_future(profile, "mps", compiled)
    if first is None or marg is None:
        return None
    vram = profile["vram_mb"]
    return _optimize_two_value(vram, first, marg, 0, max_jobs=K)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
# Wrapped in main() rather than run at module scope: importing this module
# used to execute the whole simulation and print 60 lines, which made it
# unusable as a library and impossible to unit-test its helpers quietly.


def main(argv: Sequence[str] | None = None) -> None:
    """Print the current-vs-future layout comparison for every experiment."""
    # No options of its own, but parsing keeps `fugue simulate --help` honest
    # and rejects a typo'd flag instead of ignoring it.
    argparse.ArgumentParser(
        prog="fugue simulate",
        description="Simulate layout impact of executor-specific profiles.",
    ).parse_args(argv)

    # ---------------------------------------------------------------------------
    # Print comparison table
    # ---------------------------------------------------------------------------
    any_future = any(
        v is not None
        for p in future_profiles.values()
        for k, v in p.items()
        if k != "vram_mb"
    )

    if not any_future:
        print("NOTE: future_profiles not yet measured — run `fugue profile --n 3`")
        print(
            "      Fill in the _marginal fields and re-run to see projected layout changes.\n"
        )

    header = "{:<5} {:<4} {:<6} {:>3}  {:>6} {:>6}  {:>6} {:>6}  {:>4}".format(
        "Exp", "Exec", "Comp", "K", "Cur_J", "Cur_W", "Fut_J", "Fut_W", "dJ"
    )
    print(header)
    print("-" * len(header))

    changed = []
    for exp_id, profile_key, K in experiments:
        cp = current_profiles[profile_key]
        fp = future_profiles[profile_key]
        for executor in ["mps", "ray"]:
            for compiled in [False, True]:
                if executor == "ray":
                    cur = _layout_current_ray(cp, K, compiled)
                    fut = _layout_future_ray(fp, K, compiled)
                else:
                    cur = _layout_current_mps(cp, K, compiled)
                    fut = _layout_future_mps(fp, K, compiled)

                if fut is None:
                    fut_j, fut_w, dj, flag, wflag = "TBD", "TBD", "?", "", ""
                else:
                    dj = fut["jobs"] - cur["jobs"]
                    dw = fut["workers"] - cur["workers"]
                    fut_j = fut["jobs"]
                    fut_w = fut["workers"]
                    flag = " <--" if dj != 0 else ""
                    wflag = f" (w{dw:+d})" if dw != 0 and dj == 0 else ""
                    if dj != 0:
                        changed.append(
                            (exp_id, executor, compiled, cur["jobs"], fut["jobs"], dj)
                        )

                print(
                    "{:<5} {:<4} {:<6} {:>3}  {:>6} {:>6}  {:>6} {:>6}  {:>4}{}{}".format(
                        exp_id,
                        executor,
                        str(compiled),
                        K,
                        cur["jobs"],
                        cur["workers"],
                        fut_j,
                        fut_w,
                        dj,
                        flag,
                        wflag,
                    )
                )

    print()
    if changed:
        print("CHANGED layouts (current → future):")
        for e, ex, c, cj, fj, dj in changed:
            print(f"  {e} {ex} compiled={c}: {cj} -> {fj} (dJ={dj:+d})")
    elif any_future:
        print("NO layouts changed.")

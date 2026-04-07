"""Simulate layout impact of executor-specific profiles.

Compares CURRENT profiles (single-process MemAvailable delta, uniform RAM model)
vs FUTURE profiles (N-process incremental profiler, two-value RAM model).

The two-value model separates:
  - ram_first_mb  : cold-cache cost of the 1st process (loads libs, triton cache, …)
  - ram_marginal_mb: warm-cache cost of each subsequent process (private mem only)

Estimation: N = 1 + floor((usable - first) / marginal)
vs uniform:  N =     floor(usable / ram_mb)

Fill in the _marginal fields in `future_profiles` after running:
    python -m registry.profile_resources --n 3
Then re-run this script to review dJ before committing the new profiles.
"""
import math

AVAIL_RAM = 26500
FREE_VRAM = 15000
CPUS = 8

WORKER_RAM_MB = 200
CUDA_CTX_MB = 250
RAM_SAFETY = 0.95
VRAM_SAFETY = 0.95
RAY_HEAD = 400
RAY_WORKER = 150

# ---------------------------------------------------------------------------
# Current profiles — from ram_profiles.json (single-process, uniform model)
# Matches the executor-specific MemAvailable measurements committed in:
#   add(registry): updated RAM profiles with Ray-actor measurements
# ---------------------------------------------------------------------------
current_profiles = {
    "resnet18__cifar10":            {"vram_mb": 229, "ram_mb": 1286, "ram_mb_compiled": 1697, "ram_mb_ray": 1403, "ram_mb_ray_compiled": 1869},
    "resnet50__cifar100":           {"vram_mb": 446, "ram_mb": 1337, "ram_mb_compiled": 1810, "ram_mb_ray": 1433, "ram_mb_ray_compiled": 1904},
    "mlp__cal_housing":             {"vram_mb": 20,  "ram_mb": 764,  "ram_mb_compiled": 1115, "ram_mb_ray": 877,  "ram_mb_ray_compiled": 1233},
    "mobilenet_v3_small__cifar10":  {"vram_mb": 97,  "ram_mb": 1353, "ram_mb_compiled": 2229, "ram_mb_ray": 1353, "ram_mb_ray_compiled": 2339},
    "resnet18__cifar100":           {"vram_mb": 229, "ram_mb": 1127, "ram_mb_compiled": 1718, "ram_mb_ray": 1354, "ram_mb_ray_compiled": 1801},
    "mobilenet_v3_small__cifar100": {"vram_mb": 71,  "ram_mb": 1234, "ram_mb_compiled": 2183, "ram_mb_ray": 1476, "ram_mb_ray_compiled": 2183},
    "resnet50__cifar10":            {"vram_mb": 443, "ram_mb": 1277, "ram_mb_compiled": 1838, "ram_mb_ray": 1420, "ram_mb_ray_compiled": 1992},
    "simplecnn__cifar10":           {"vram_mb": 39,  "ram_mb": 1124, "ram_mb_compiled": 1551, "ram_mb_ray": 1284, "ram_mb_ray_compiled": 1551},
}

# ---------------------------------------------------------------------------
# Future profiles — N-process incremental profiler (two-value model).
# Measured with: python -m registry.profile_resources --n 3
# ram_mb / ram_mb_ray  = first-process (cold) cost
# ram_mb_marginal / …  = warm marginal (avg of procs 2..n)
#
# Note: when marginal >= first the estimator falls back to uniform (same as
# hardware.py). Several entries show marginal > first due to measurement
# noise; those rows will produce the same layout as current.
# ---------------------------------------------------------------------------
future_profiles = {
    "resnet18__cifar10":            {"vram_mb": 229, "ram_mb": 1162, "ram_mb_marginal": 1099, "ram_mb_compiled": 2223, "ram_mb_marginal_compiled": 1548, "ram_mb_ray": 1252, "ram_mb_ray_marginal": 1112, "ram_mb_ray_compiled": 2016, "ram_mb_ray_marginal_compiled": 1564},
    "resnet50__cifar100":           {"vram_mb": 446, "ram_mb": 1130, "ram_mb_marginal": 1149, "ram_mb_compiled": 2534, "ram_mb_marginal_compiled": 1482, "ram_mb_ray": 1136, "ram_mb_ray_marginal": 1136, "ram_mb_ray_compiled": 2223, "ram_mb_ray_marginal_compiled": 1600},
    "mlp__cal_housing":             {"vram_mb": 20,  "ram_mb": 737,  "ram_mb_marginal": 782,  "ram_mb_compiled": 1555, "ram_mb_marginal_compiled": 1173, "ram_mb_ray": 869,  "ram_mb_ray_marginal": 792,  "ram_mb_ray_compiled": 1086, "ram_mb_ray_marginal_compiled": 958},
    "mobilenet_v3_small__cifar10":  {"vram_mb": 97,  "ram_mb": 1093, "ram_mb_marginal": 1187, "ram_mb_compiled": 3174, "ram_mb_marginal_compiled": 1682, "ram_mb_ray": 1327, "ram_mb_ray_marginal": 756,  "ram_mb_ray_compiled": 2489, "ram_mb_ray_marginal_compiled": 1928},
    "resnet18__cifar100":           {"vram_mb": 229, "ram_mb": 1048, "ram_mb_marginal": 1080, "ram_mb_compiled": 2094, "ram_mb_marginal_compiled": 1584, "ram_mb_ray": 816,  "ram_mb_ray_marginal": 816,  "ram_mb_ray_compiled": 1976, "ram_mb_ray_marginal_compiled": 1543},
    "mobilenet_v3_small__cifar100": {"vram_mb": 71,  "ram_mb": 1140, "ram_mb_marginal": 1173, "ram_mb_compiled": 2416, "ram_mb_marginal_compiled": 1896, "ram_mb_ray": 995,  "ram_mb_ray_marginal": 995,  "ram_mb_ray_compiled": 2275, "ram_mb_ray_marginal_compiled": 1932},
    "resnet50__cifar10":            {"vram_mb": 444, "ram_mb": 1027, "ram_mb_marginal": 1153, "ram_mb_compiled": 2288, "ram_mb_marginal_compiled": 1590, "ram_mb_ray": 1154, "ram_mb_ray_marginal": 1154, "ram_mb_ray_compiled": 2205, "ram_mb_ray_marginal_compiled": 1607},
    "simplecnn__cifar10":           {"vram_mb": 39,  "ram_mb": 1072, "ram_mb_marginal": 979,  "ram_mb_compiled": 1853, "ram_mb_marginal_compiled": 1377, "ram_mb_ray": 784,  "ram_mb_ray_marginal": 784,  "ram_mb_ray_compiled": 1744, "ram_mb_ray_marginal_compiled": 1403},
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


def _optimize_two_value(vram_mb, ram_first, ram_marginal, ray_overhead_mb, max_jobs=None):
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
            return profile.get("ram_mb_ray_compiled", profile.get("ram_mb_compiled", profile["ram_mb"]))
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
    if first is None or marg is None:
        return None
    vram = profile["vram_mb"]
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
# Print comparison table
# ---------------------------------------------------------------------------
any_future = any(
    v is not None
    for p in future_profiles.values()
    for k, v in p.items()
    if k != "vram_mb"
)

if not any_future:
    print("NOTE: future_profiles not yet measured — run `python -m registry.profile_resources --n 3`")
    print("      Fill in the _marginal fields and re-run to see projected layout changes.\n")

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
                wflag = " (w{:+d})".format(dw) if dw != 0 and dj == 0 else ""
                if dj != 0:
                    changed.append((exp_id, executor, compiled, cur["jobs"], fut["jobs"], dj))

            print(
                "{:<5} {:<4} {:<6} {:>3}  {:>6} {:>6}  {:>6} {:>6}  {:>4}{}{}".format(
                    exp_id, executor, str(compiled), K,
                    cur["jobs"], cur["workers"],
                    fut_j, fut_w,
                    dj, flag, wflag,
                )
            )

print()
if changed:
    print("CHANGED layouts (current → future):")
    for e, ex, c, cj, fj, dj in changed:
        print(f"  {e} {ex} compiled={c}: {cj} -> {fj} (dJ={dj:+d})")
elif any_future:
    print("NO layouts changed.")

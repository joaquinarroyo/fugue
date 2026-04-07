"""Simulate layout impact of executor-specific profiles.

Compares OLD profiles (subprocess-only, shared by MPS and Ray)
vs NEW profiles (subprocess for MPS, Ray-actor for Ray).
"""
import math
import json

AVAIL_RAM = 26500
FREE_VRAM = 15000
CPUS = 8

WORKER_RAM_MB = 200
CUDA_CTX_MB = 250
RAM_SAFETY = 0.95
VRAM_SAFETY = 0.95
RAY_HEAD = 400
RAY_WORKER = 150

# Old profiles (subprocess-only, same value used for MPS and Ray)
old_profiles = {
    "resnet18__cifar10":             {"vram_mb": 229, "ram_mb": 1118, "ram_mb_compiled": 1708},
    "resnet50__cifar100":            {"vram_mb": 446, "ram_mb": 1015, "ram_mb_compiled": 1867},
    "mlp__cal_housing":              {"vram_mb": 20,  "ram_mb": 749,  "ram_mb_compiled": 1147},
    "mobilenet_v3_small__cifar10":   {"vram_mb": 97,  "ram_mb": 1218, "ram_mb_compiled": 2207},
    "resnet18__cifar100":            {"vram_mb": 229, "ram_mb": 939,  "ram_mb_compiled": 1571},
    "mobilenet_v3_small__cifar100":  {"vram_mb": 71,  "ram_mb": 1165, "ram_mb_compiled": 2060},
    "resnet50__cifar10":             {"vram_mb": 444, "ram_mb": 1071, "ram_mb_compiled": 1822},
    "simplecnn__cifar10":            {"vram_mb": 39,  "ram_mb": 1051, "ram_mb_compiled": 1366},
}

# New profiles (executor-specific: ram_mb for MPS, ram_mb_ray for Ray)
new_profiles = {
    "resnet18__cifar10":             {"vram_mb": 229, "ram_mb": 1126, "ram_mb_compiled": 1677, "ram_mb_ray": 1227, "ram_mb_ray_compiled": 2017},
    "resnet50__cifar100":            {"vram_mb": 446, "ram_mb": 1161, "ram_mb_compiled": 1830, "ram_mb_ray": 683,  "ram_mb_ray_compiled": 2217},
    "mlp__cal_housing":              {"vram_mb": 20,  "ram_mb": 742,  "ram_mb_compiled": 1115, "ram_mb_ray": 875,  "ram_mb_ray_compiled": 1521},
    "mobilenet_v3_small__cifar10":   {"vram_mb": 97,  "ram_mb": 1211, "ram_mb_compiled": 2037, "ram_mb_ray": 807,  "ram_mb_ray_compiled": 1983},
    "resnet18__cifar100":            {"vram_mb": 229, "ram_mb": 1014, "ram_mb_compiled": 1557, "ram_mb_ray": 1197, "ram_mb_ray_compiled": 1440},
    "mobilenet_v3_small__cifar100":  {"vram_mb": 71,  "ram_mb": 1203, "ram_mb_compiled": 2099, "ram_mb_ray": 1316, "ram_mb_ray_compiled": 2444},
    "resnet50__cifar10":             {"vram_mb": 444, "ram_mb": 1001, "ram_mb_compiled": 1811, "ram_mb_ray": 1257, "ram_mb_ray_compiled": 2223},
    "simplecnn__cifar10":            {"vram_mb": 39,  "ram_mb": 1071, "ram_mb_compiled": 1363, "ram_mb_ray": 632,  "ram_mb_ray_compiled": 1730},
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


def estimate(vram_mb, ram_mb, num_workers, ray_overhead_mb):
    eff_cores = 0.5 + 2 * max(num_workers, 0) * 0.25
    cpu_limit = max(1, math.floor((CPUS * 2) / eff_cores))
    usable_ram = (AVAIL_RAM - ray_overhead_mb) * RAM_SAFETY
    worker_oh = num_workers * 2 * WORKER_RAM_MB
    ram_per_job = ram_mb + worker_oh
    ram_limit = max(1, math.floor(usable_ram / ram_per_job))
    usable_vram = FREE_VRAM * VRAM_SAFETY
    ctx = CUDA_CTX_MB if ray_overhead_mb > 0 else 0
    vram_per_job = vram_mb + ctx
    vram_limit = max(1, math.floor(usable_vram / vram_per_job))
    return min(cpu_limit, ram_limit, vram_limit)


def optimize_layout(vram_mb, ram_mb, ray_overhead_mb, max_jobs=None):
    best = {"jobs": 1, "workers": 0}
    for w in range(CPUS + 1):
        hw = estimate(vram_mb, ram_mb, w, ray_overhead_mb)
        eff = min(max_jobs, hw) if max_jobs else hw
        if eff > best["jobs"] or (eff == best["jobs"] and w > best["workers"]):
            best = {"jobs": eff, "workers": w}
    return best


def _get_ram(profile, executor, compiled):
    """Pick the right RAM field for a given executor and compile mode."""
    if executor == "ray":
        if compiled:
            return profile.get("ram_mb_ray_compiled",
                               profile.get("ram_mb_compiled", profile["ram_mb"]))
        return profile.get("ram_mb_ray", profile["ram_mb"])
    # MPS / subprocess
    if compiled:
        return profile.get("ram_mb_compiled", profile["ram_mb"])
    return profile["ram_mb"]


def ray_two_pass(profile, K, compiled):
    ram = _get_ram(profile, "ray", compiled)
    vram = profile["vram_mb"]
    p1 = optimize_layout(vram, ram, RAY_HEAD)
    total_oh = RAY_HEAD + p1["jobs"] * RAY_WORKER
    p2 = optimize_layout(vram, ram, total_oh, max_jobs=K)
    return p2


def mps_layout(profile, K, compiled):
    ram = _get_ram(profile, "mps", compiled)
    vram = profile["vram_mb"]
    return optimize_layout(vram, ram, 0, max_jobs=K)


header = "{:<5} {:<4} {:<6} {:>3}  {:>5} {:>5}  {:>5} {:>5}  {:>4}".format(
    "Exp", "Exec", "Comp", "K", "Old_J", "Old_W", "New_J", "New_W", "dJ"
)
print(header)
print("-" * len(header))

changed = []
for exp_id, profile_key, K in experiments:
    op = old_profiles[profile_key]
    np_ = new_profiles[profile_key]
    for executor in ["mps", "ray"]:
        for compiled in [False, True]:
            if executor == "ray":
                old = ray_two_pass(op, K, compiled)
                new = ray_two_pass(np_, K, compiled)
            else:
                old = mps_layout(op, K, compiled)
                new = mps_layout(np_, K, compiled)
            dj = new["jobs"] - old["jobs"]
            dw = new["workers"] - old["workers"]
            flag = " <--" if dj != 0 else ""
            wflag = " (w{:+d})".format(dw) if dw != 0 and dj == 0 else ""
            print(
                "{:<5} {:<4} {:<6} {:>3}  {:>5} {:>5}  {:>5} {:>5}  {:>+4}{}{}".format(
                    exp_id, executor, str(compiled), K,
                    old["jobs"], old["workers"],
                    new["jobs"], new["workers"],
                    dj, flag, wflag,
                )
            )
            if dj != 0:
                changed.append((exp_id, executor, compiled, old["jobs"], new["jobs"], dj))

print()
if changed:
    print("CHANGED layouts:")
    for e, ex, c, oj, nj, dj in changed:
        print(f"  {e} {ex} compiled={c}: {oj} -> {nj} (dJ={dj:+d})")
else:
    print("NO layouts changed.")

"""Simulate layout impact of MemAvailable-based profiles."""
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

# Old profiles (VmRSS-based)
old_profiles = {
    "resnet18__cifar10":             {"vram_mb": 228, "ram_mb": 894,  "ram_mb_compiled": 1039},
    "resnet50__cifar100":            {"vram_mb": 446, "ram_mb": 942,  "ram_mb_compiled": 1222},
    "mlp__cal_housing":              {"vram_mb": 20,  "ram_mb": 392,  "ram_mb_compiled": 419},
    "mobilenet_v3_small__cifar10":   {"vram_mb": 97,  "ram_mb": 1030, "ram_mb_compiled": 1539},
    "resnet18__cifar100":            {"vram_mb": 229, "ram_mb": 848,  "ram_mb_compiled": 992},
    "mobilenet_v3_small__cifar100":  {"vram_mb": 71,  "ram_mb": 1006, "ram_mb_compiled": 1450},
    "resnet50__cifar10":             {"vram_mb": 444, "ram_mb": 944,  "ram_mb_compiled": 1216},
    "simplecnn__cifar10":            {"vram_mb": 39,  "ram_mb": 784,  "ram_mb_compiled": 814},
}

# New profiles (MemAvailable-based)
new_profiles = {
    "resnet18__cifar10":             {"vram_mb": 229, "ram_mb": 1118, "ram_mb_compiled": 1708},
    "resnet50__cifar100":            {"vram_mb": 446, "ram_mb": 1015, "ram_mb_compiled": 1867},
    "mlp__cal_housing":              {"vram_mb": 20,  "ram_mb": 749,  "ram_mb_compiled": 1147},
    "mobilenet_v3_small__cifar10":   {"vram_mb": 97,  "ram_mb": 1218, "ram_mb_compiled": 2207},
    "resnet18__cifar100":            {"vram_mb": 229, "ram_mb": 939,  "ram_mb_compiled": 1571},
    "mobilenet_v3_small__cifar100":  {"vram_mb": 71,  "ram_mb": 1165, "ram_mb_compiled": 2060},
    "resnet50__cifar10":             {"vram_mb": 444, "ram_mb": 1071, "ram_mb_compiled": 1822},
    "simplecnn__cifar10":            {"vram_mb": 39,  "ram_mb": 1051, "ram_mb_compiled": 1366},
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


def ray_two_pass(profile, K):
    ram = profile.get("ram_mb_compiled", profile["ram_mb"])
    vram = profile["vram_mb"]
    p1 = optimize_layout(vram, ram, RAY_HEAD)
    total_oh = RAY_HEAD + p1["jobs"] * RAY_WORKER
    p2 = optimize_layout(vram, ram, total_oh, max_jobs=K)
    return p2


def mps_layout(profile, K):
    ram = profile.get("ram_mb_compiled", profile["ram_mb"])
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
            op_use = {"vram_mb": op["vram_mb"], "ram_mb": op["ram_mb_compiled"] if compiled else op["ram_mb"]}
            np_use = {"vram_mb": np_["vram_mb"], "ram_mb": np_["ram_mb_compiled"] if compiled else np_["ram_mb"]}
            if executor == "ray":
                old = ray_two_pass(op_use, K)
                new = ray_two_pass(np_use, K)
            else:
                old = mps_layout(op_use, K)
                new = mps_layout(np_use, K)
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
    print("NO layouts changed. All experiments keep the same max_parallel.")

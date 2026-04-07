"""Simulate layout impact of changing RAY_WORKER_OVERHEAD_MB from 150 to 300."""
import math
import json

# Derived from pass-1 log output: jobs=15 with workers=0, overhead=400
# → 25679 ≤ MemAvail < 27364. Use midpoint.
AVAIL_RAM = 26500
FREE_VRAM = 15000
CPUS = 8

WORKER_RAM_MB = 200
CUDA_CTX_MB = 250
RAM_SAFETY = 0.95
VRAM_SAFETY = 0.95
RAY_HEAD = 400
OLD_RAY_WORKER = 150
NEW_RAY_WORKER = 300

with open("registry/ram_profiles.json") as f:
    profiles = json.load(f)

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


def optimize_layout(vram_mb, ram_mb, ray_overhead_mb, max_jobs=None, ray_worker_oh=0):
    best = {"jobs": 1, "workers": 0}
    for w in range(CPUS + 1):
        hw = estimate(vram_mb, ram_mb, w, ray_overhead_mb)
        eff = min(max_jobs, hw) if max_jobs else hw
        if eff > best["jobs"] or (eff == best["jobs"] and w > best["workers"]):
            best = {"jobs": eff, "workers": w}
    return best


def ray_two_pass(profile, K, compiled, ray_worker_oh):
    ram = profile["ram_mb_compiled"] if compiled else profile["ram_mb"]
    vram = profile["vram_mb"]
    p1 = optimize_layout(vram, ram, RAY_HEAD, ray_worker_oh=ray_worker_oh)
    total_oh = RAY_HEAD + p1["jobs"] * ray_worker_oh
    p2 = optimize_layout(vram, ram, total_oh, max_jobs=K, ray_worker_oh=ray_worker_oh)
    return p2


def mps_layout(profile, K, compiled):
    ram = profile["ram_mb_compiled"] if compiled else profile["ram_mb"]
    vram = profile["vram_mb"]
    return optimize_layout(vram, ram, 0, max_jobs=K)


header = "{:<5} {:<6} {:<6} {:>3}  {:>5} {:>5}  {:>5} {:>5}  {:>4}".format(
    "Exp", "Exec", "Comp", "K", "Old_J", "Old_W", "New_J", "New_W", "dJ"
)
print(header)
print("-" * len(header))

changed = []
for exp_id, profile_key, K in experiments:
    p = profiles[profile_key]
    for executor in ["mps", "ray"]:
        for compiled in [False, True]:
            if executor == "ray":
                old = ray_two_pass(p, K, compiled, OLD_RAY_WORKER)
                new = ray_two_pass(p, K, compiled, NEW_RAY_WORKER)
            else:
                old = mps_layout(p, K, compiled)
                new = old  # MPS unaffected
            dj = new["jobs"] - old["jobs"]
            dw = new["workers"] - old["workers"]
            flag = " <-- CHANGED!" if dj != 0 else ""
            wflag = " (w{:+d})".format(dw) if dw != 0 and dj == 0 else ""
            print(
                "{:<5} {:<6} {:<6} {:>3}  {:>5} {:>5}  {:>5} {:>5}  {:>+4}{}{}".format(
                    exp_id, executor, str(compiled), K,
                    old["jobs"], old["workers"],
                    new["jobs"], new["workers"],
                    dj, flag, wflag,
                )
            )
            if dj != 0:
                changed.append((exp_id, executor, compiled, dj))

print()
if changed:
    print("CHANGED layouts:")
    for e, ex, c, dj in changed:
        print("  {} {} compiled={}: dJ={:+d}".format(e, ex, c, dj))
else:
    print("NO layouts changed. All experiments keep the same max_parallel.")

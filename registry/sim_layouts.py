"""Quick simulation: compare old vs new (+200 MB) profiles on all layouts."""
import math
import json

AVAIL_RAM = 26880  # ~29.4 GB total - ~2.5 GB OS
FREE_VRAM = 15000
CPUS = 8

WORKER_RAM_MB = 200
CUDA_CTX_MB = 250
RAM_SAFETY = 0.95
VRAM_SAFETY = 0.95
RAY_HEAD = 400
RAY_WORKER = 150

with open("registry/ram_profiles.json") as f:
    profiles_old = json.load(f)

profiles_new = {}
for k, v in profiles_old.items():
    profiles_new[k] = {
        "vram_mb": v["vram_mb"],
        "ram_mb": v["ram_mb"] + 200,
        "ram_mb_compiled": v["ram_mb_compiled"] + 200,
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


def ray_two_pass(profile, K, compiled):
    ram = profile["ram_mb_compiled"] if compiled else profile["ram_mb"]
    vram = profile["vram_mb"]
    p1 = optimize_layout(vram, ram, RAY_HEAD)
    total_oh = RAY_HEAD + p1["jobs"] * RAY_WORKER
    p2 = optimize_layout(vram, ram, total_oh, max_jobs=K)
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
    p_old = profiles_old[profile_key]
    p_new = profiles_new[profile_key]
    for executor in ["mps", "ray"]:
        for compiled in [False, True]:
            if executor == "ray":
                old = ray_two_pass(p_old, K, compiled)
                new = ray_two_pass(p_new, K, compiled)
            else:
                old = mps_layout(p_old, K, compiled)
                new = mps_layout(p_new, K, compiled)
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

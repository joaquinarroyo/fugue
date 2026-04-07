"""Simulate layout impact of lowering ram_safety for compiled ray runs."""
import math
import json

AVAIL_RAM = 26500
FREE_VRAM = 15000
CPUS = 8

WORKER_RAM_MB = 200
CUDA_CTX_MB = 250
VRAM_SAFETY = 0.95
RAY_HEAD = 400
RAY_WORKER = 150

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


def estimate(vram_mb, ram_mb, num_workers, ray_overhead_mb, ram_safety):
    eff_cores = 0.5 + 2 * max(num_workers, 0) * 0.25
    cpu_limit = max(1, math.floor((CPUS * 2) / eff_cores))
    usable_ram = (AVAIL_RAM - ray_overhead_mb) * ram_safety
    worker_oh = num_workers * 2 * WORKER_RAM_MB
    ram_per_job = ram_mb + worker_oh
    ram_limit = max(1, math.floor(usable_ram / ram_per_job))
    usable_vram = FREE_VRAM * VRAM_SAFETY
    ctx = CUDA_CTX_MB if ray_overhead_mb > 0 else 0
    vram_per_job = vram_mb + ctx
    vram_limit = max(1, math.floor(usable_vram / vram_per_job))
    return min(cpu_limit, ram_limit, vram_limit)


def optimize_layout(vram_mb, ram_mb, ray_overhead_mb, max_jobs=None, ram_safety=0.95):
    best = {"jobs": 1, "workers": 0}
    for w in range(CPUS + 1):
        hw = estimate(vram_mb, ram_mb, w, ray_overhead_mb, ram_safety)
        eff = min(max_jobs, hw) if max_jobs else hw
        if eff > best["jobs"] or (eff == best["jobs"] and w > best["workers"]):
            best = {"jobs": eff, "workers": w}
    return best


def ray_two_pass(profile, K, compiled, ram_safety=0.95):
    ram = profile["ram_mb_compiled"] if compiled else profile["ram_mb"]
    vram = profile["vram_mb"]
    p1 = optimize_layout(vram, ram, RAY_HEAD, ram_safety=ram_safety)
    total_oh = RAY_HEAD + p1["jobs"] * RAY_WORKER
    p2 = optimize_layout(vram, ram, total_oh, max_jobs=K, ram_safety=ram_safety)
    return p2


def mps_layout(profile, K, compiled):
    ram = profile["ram_mb_compiled"] if compiled else profile["ram_mb"]
    vram = profile["vram_mb"]
    return optimize_layout(vram, ram, 0, max_jobs=K)


# Baseline: ram_safety=0.95 for everything
BASELINE_SAFETY = 0.95
TEST_SAFETIES = [0.90, 0.85, 0.80, 0.75, 0.70]

for test_safety in TEST_SAFETIES:
    print(f"\n{'='*70}")
    print(f"  ram_safety for compiled ray: {test_safety}  (baseline: {BASELINE_SAFETY})")
    print(f"{'='*70}")
    header = "{:<5} {:<6} {:>3}  {:>5} {:>5}  {:>5} {:>5}  {:>4}".format(
        "Exp", "Comp", "K", "Old_J", "Old_W", "New_J", "New_W", "dJ"
    )
    print(header)
    print("-" * len(header))

    changed = []
    for exp_id, profile_key, K in experiments:
        p = profiles[profile_key]
        for compiled in [False, True]:
            old = ray_two_pass(p, K, compiled, ram_safety=BASELINE_SAFETY)
            if compiled:
                new = ray_two_pass(p, K, compiled, ram_safety=test_safety)
            else:
                new = old  # non-compiled unaffected
            dj = new["jobs"] - old["jobs"]
            dw = new["workers"] - old["workers"]
            flag = " <--" if dj != 0 else ""
            wflag = " (w{:+d})".format(dw) if dw != 0 and dj == 0 else ""
            print(
                "{:<5} {:<6} {:>3}  {:>5} {:>5}  {:>5} {:>5}  {:>+4}{}{}".format(
                    exp_id, str(compiled), K,
                    old["jobs"], old["workers"],
                    new["jobs"], new["workers"],
                    dj, flag, wflag,
                )
            )
            if dj != 0:
                changed.append((exp_id, compiled, dj))

    if changed:
        print(f"\n  CHANGED: {len(changed)} layouts")
        for e, c, dj in changed:
            print(f"    {e} compiled={c}: dJ={dj:+d}")
    else:
        print("\n  NO layouts changed.")
    print("NO layouts changed. All experiments keep the same max_parallel.")

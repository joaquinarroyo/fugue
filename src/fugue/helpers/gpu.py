"""The slug that identifies a GPU across runs, results and profiles.

Apart from :mod:`helpers.hardware` on purpose: that module imports torch, and
the figures need this function. A figure reads the device name out of the
results file rather than off the driver, so what it has is a string — which is
also all this derivation ever needed. ``HardwareInfo.get_gpu_key`` asks torch
for the name and then calls this, so the runtime and the figures cannot
disagree about which bucket of ``ram_profiles.json`` a run belongs to.
"""

from __future__ import annotations

import re

#: Vendor sub-brands that say nothing about which card this is.
_SUB_BRANDS = {"tesla", "geforce"}


def gpu_key_from_name(name: str) -> str:
    """Slug for a device name, as used to namespace ``ram_profiles.json``.

    Examples:
        "Tesla T4"                 -> "nvidia-t4"
        "NVIDIA L4"                -> "nvidia-l4"
        "NVIDIA A100-SXM4-40GB"    -> "nvidia-a100-sxm4-40gb"
        "NVIDIA GeForce RTX 4090"  -> "nvidia-rtx-4090"
    """
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    tokens = [t for t in slug.split("-") if t and t not in _SUB_BRANDS]
    if not tokens:
        return "nvidia-unknown"
    if tokens[0] != "nvidia":
        tokens.insert(0, "nvidia")
    return "-".join(tokens)

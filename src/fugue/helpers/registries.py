"""Experiment registry: configurations, resource profiles, model/dataset access.

Contains:
- ModelSpec: pairs an ``nn.Module`` with the measured resource profile the
  concurrency estimator needs
- Registries: experiment definitions (``experiments.json``), RAM/VRAM profiles
  (``ram_profiles.json``), and the lookup entry points for models and datasets

Architectures live in :mod:`helpers.models`, dataset loaders in
:mod:`helpers.datasets`.  Both register themselves through
:mod:`helpers.extensions`, which is also how code outside this repository adds
its own without editing anything here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch.nn as nn

# Importing ``datasets`` and ``models`` is what registers every built-in.  Kept
# as explicit imports (rather than a plugin scan) so the built-ins are always
# present even when $FUGUE_PLUGINS is unset.
from fugue.helpers import datasets as _builtin_datasets  # noqa: F401
from fugue.helpers import models as _builtin_models  # noqa: F401
from fugue.helpers import paths
from fugue.helpers.extensions import (
    DatasetBundle,
    available_datasets,
    available_models,
    get_dataset_loader,
    get_model_builder,
)


class ModelSpec(nn.Module):
    """
    Wrapper that pairs an nn.Module with the resource profile (VRAM / RAM estimates) needed by the concurrency estimator.

    Fields:
        module: The neural network module to wrap
        vram_mb: Estimated VRAM consumption in megabytes
        ram_mb: First-process RAM for MPS/subprocess (cold page-cache cost)
        ram_mb_marginal: Warm marginal RAM per additional MPS process (None = use ram_mb)
        ram_mb_compiled: First-process RAM for compiled MPS (None = use ram_mb)
        ram_mb_marginal_compiled: Warm marginal RAM per additional compiled MPS process (None = use ram_mb_compiled)
        ram_mb_ray: First-actor RAM for Ray base (None = use ram_mb)
        ram_mb_ray_marginal: Warm marginal RAM per additional Ray actor (None = use ram_mb_ray)
        ram_mb_ray_compiled: Per-actor RAM for compiled Ray — measured concurrently (None = use ram_mb_compiled)
        ram_mb_ray_marginal_compiled: Not used (compiled Ray forces uniform model); always None
    """

    _KNOWN_FIELDS = {
        "vram_mb",
        "ram_mb",
        "ram_mb_marginal",
        "ram_mb_compiled",
        "ram_mb_marginal_compiled",
        "ram_mb_ray",
        "ram_mb_ray_marginal",
        "ram_mb_ray_compiled",
        "ram_mb_ray_marginal_compiled",
    }

    def __init__(
        self,
        module: nn.Module,
        *,
        vram_mb: float | None = None,
        ram_mb: float | None = None,
        ram_mb_marginal: float | None = None,
        ram_mb_compiled: float | None = None,
        ram_mb_marginal_compiled: float | None = None,
        ram_mb_ray: float | None = None,
        ram_mb_ray_marginal: float | None = None,
        ram_mb_ray_compiled: float | None = None,
        ram_mb_ray_marginal_compiled: float | None = None,
    ):
        super().__init__()
        self.module = module
        self.vram_mb = vram_mb
        self.ram_mb = ram_mb
        self.ram_mb_marginal = ram_mb_marginal
        self.ram_mb_compiled = ram_mb_compiled
        self.ram_mb_marginal_compiled = ram_mb_marginal_compiled
        self.ram_mb_ray = ram_mb_ray
        self.ram_mb_ray_marginal = ram_mb_ray_marginal
        self.ram_mb_ray_compiled = ram_mb_ray_compiled
        self.ram_mb_ray_marginal_compiled = ram_mb_ray_marginal_compiled

    # ---- nn.Module delegation ---- #
    def forward(self, *args, **kwargs):
        """
        Forward pass delegation to wrapped module.

        Args:
            *args: Positional arguments passed to the wrapped module
            **kwargs: Keyword arguments passed to the wrapped module

        Returns:
            Output from the wrapped module's forward pass
        """
        return self.module(*args, **kwargs)


#: Reserved key inside a GPU bucket of ``ram_profiles.json`` for what is
#: measured per machine rather than per (model, dataset). Not a pair: it never
#: matches ``model__dataset`` and ``Registries.PROFILES`` leaves it out.
HOST_KEY = "_host"


class _RegistriesMeta(type):
    """Resolves ``GPU_KEY`` / ``PROFILES`` on first access instead of at import.

    WHY THIS EXISTS.  Both used to be plain class attributes, so they were
    evaluated while ``helpers.registries`` was still being imported.  On a GPU
    with no bucket in ``ram_profiles.json`` that made the *import* raise — and
    because ``registry.profile_resources`` imports this module too, the
    profiler that generates the missing bucket could not start either.  The
    framework refused to run on any GPU it had not already been profiled on,
    and the error message pointed at a command that hit the same wall.

    Deferring resolution means importing always works; only code that actually
    reads a profile pays the check, and the profiler never does.
    """

    _gpu_index: int = 0
    _gpu_key: str | None = None
    _profiles: dict[str, dict[str, float]] | None = None
    _host_profile: dict[str, float] | None = None
    _runs: dict[str, dict[str, Any]] | None = None

    @property
    def RUNS(cls) -> dict[str, dict[str, Any]]:
        """Every experiment that can be run, by id.

        What ships (:data:`helpers.experiments.BUILTIN`), plus what a plugin
        registered, plus whatever the user's own ``experiments.json`` adds —
        in that order, so a definition of theirs under an id that already
        exists wins, and says so.

        Resolved on first read rather than at import: a plugin loaded after
        this module would otherwise define experiments nobody ever sees.
        """
        if cls._runs is None:
            from fugue.helpers.experiments import catalogue, registered, stored

            for exp_id in sorted(set(stored()) & set(registered())):
                print(
                    f"  [WARN] {exp_id} redefined by your experiments.json, "
                    f"overriding the built-in one. Recorded runs under that id "
                    f"describe the definition that was in place when they ran."
                )
            cls._runs = catalogue()
        return cls._runs

    @property
    def GPU_KEY(cls) -> str:
        """Slug of the active GPU, e.g. ``nvidia-t4``. Resolved once."""
        if cls._gpu_key is None:
            cls._gpu_key = cls._resolve_active_gpu_key(  # type: ignore[attr-defined]
                cls.ALL_PROFILES,  # type: ignore[attr-defined]
                cls._gpu_index,
            )
        return cls._gpu_key

    @property
    def PROFILES(cls) -> dict[str, dict[str, float]]:
        """Resource profiles for the active GPU, keyed ``model__dataset``.

        Empty when this GPU was never profiled — a missing profile costs
        accuracy in the concurrency estimate, not the ability to run.
        """
        if cls._profiles is None:
            bucket = cls.ALL_PROFILES.get(cls.GPU_KEY, {})  # type: ignore[attr-defined]
            cls._profiles = {k: v for k, v in bucket.items() if k != HOST_KEY}
        return cls._profiles

    @property
    def HOST(cls) -> dict[str, float]:
        """Host-level measurements for the active GPU's machine (``_host``).

        What the machine costs per process rather than per (model, dataset):
        RAM per DataLoader worker, per Ray actor, Ray's head node. Empty when
        never measured, which leaves every executor that needs one of them
        without an estimate (see ``ExecutionStrategy.missing_profile_fields``).
        """
        if cls._host_profile is None:
            bucket = cls.ALL_PROFILES.get(cls.GPU_KEY, {})  # type: ignore[attr-defined]
            cls._host_profile = dict(bucket.get(HOST_KEY, {}))
        return cls._host_profile

    def use_gpu(cls, gpu_index: int) -> None:
        """Read the profiles of this card from now on (``--gpu``).

        On a machine with two different cards, device 0's measurements would
        otherwise plan a run on device 1, while ``fugue profile --gpu 1``
        stores them under the right one.
        """
        if gpu_index != cls._gpu_index:
            cls._gpu_index = gpu_index
            cls.reset_profile_cache()

    def reset_profile_cache(cls) -> None:
        """Forget the resolved GPU. Used by tests that simulate other hardware."""
        cls._gpu_key = None
        cls._profiles = None
        cls._host_profile = None

    def reset_runs_cache(cls) -> None:
        """Forget the resolved experiments. Used by tests that swap the file."""
        cls._runs = None


class Registries(metaclass=_RegistriesMeta):
    """
    Central registry for experiment configurations, resource profiles, models and datasets.

    RUNS: Every experiment that can be run — the built-in catalogue in
        :mod:`helpers.experiments`, plus anything a plugin registered or the
        user's own ``experiments.json`` adds. Each entry describes dataset,
        model, type ('ensemble', 'cv', 'hpo', 'multi_model'), training
        hyperparameters and free-form notes.

    ALL_PROFILES: Every measured resource profile, nested by GPU slug and then
        by ``model__dataset``. Each bucket may also hold ``_host``
        (:data:`HOST_KEY`), the machine-level measurements.

    PROFILES / GPU_KEY: The pairs of the GPU this process is running on, and
        its slug. Resolved lazily — see :class:`_RegistriesMeta`.

    HOST: That bucket's ``_host`` section.

    Methods:
        - build_module(): Instantiate a bare nn.Module by name (no profile needed)
        - get_model(): ModelSpec = nn.Module + resource profile
        - get_dataset(): Load a dataset by name
    """

    @staticmethod
    def _load_json(filename: str) -> dict[str, Any]:
        """Load one of the stored registries, or start from nothing.

        A missing file is the ordinary state of a fresh directory — nobody has
        defined an experiment or measured a profile yet — so it reads as empty
        and the writers create it. Raising instead meant that pointing
        ``$FUGUE_REGISTRY_DIR`` somewhere new made the tool refuse to start,
        rather than letting you build the file up from there.

        There is no search: what is not in the directory that owns this file
        does not exist. Falling back to a copy inside the package would quietly
        train against experiment definitions the caller thought they had
        replaced.

        Which directory that is depends on the file, because the two have
        opposite lives — experiments are written, profiles are measured — and a
        single knob for both meant redirecting one lost the other.
        """
        directory = (
            paths.profiles_dir()
            if filename == "ram_profiles.json"
            else paths.experiments_dir()
        )
        p = directory / filename
        if not p.exists():
            print(f"  [WARN] no {filename} in {p.parent} — starting empty.")
            return {}
        with p.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _resolve_active_gpu_key(
        all_profiles: dict[str, dict[str, dict[str, float]]],
        gpu_index: int = 0,
    ) -> str:
        """
        Pick the GPU key whose profiles should be used at runtime.

        Uses ``HardwareInfo.get_gpu_key()``. Without CUDA there is no card to
        have profiles, so the key matches no bucket and everything reads as
        unprofiled; ``fugue simulate --card`` names one to plan for.

        A GPU with no bucket keeps its own key, which resolves to an empty
        profile dict. It never falls back to another card's numbers:
        scheduling an A100 with a T4's memory measurements would silently
        produce a wrong concurrency layout, which is worse than having none.
        """
        from fugue.helpers.hardware import HardwareInfo

        try:
            gpu_key = HardwareInfo.get_gpu_key(gpu_index)
        except Exception:
            return "unknown-gpu"
        if gpu_key not in all_profiles:
            print(
                f"  [WARN] No RAM/VRAM profiles for GPU {gpu_key!r} "
                f"(profiled: {list(all_profiles)}). Concurrency cannot be "
                f"estimated; runs will launch every job at once unless you pass "
                f"--max-parallel. Measure them with `fugue profile`."
            )
        return gpu_key

    ALL_PROFILES: dict[str, dict[str, dict[str, float]]] = _load_json(
        "ram_profiles.json"
    )

    @staticmethod
    def define_experiment(exp_id: str, config: dict[str, Any]) -> dict[str, Any]:
        """Add an experiment definition for this process only.

        Everything downstream reads experiments out of ``RUNS``, so a run that
        was described on the command line rather than written into
        ``experiments.json`` only has to land here first. Nothing is persisted:
        the definition lives as long as the process does, and the results it
        writes carry ``exp_id`` like any other run.
        """
        if exp_id in Registries.RUNS:
            raise ValueError(
                f"experiment {exp_id!r} is already defined in the registry; "
                f"pass --name to give this one an id of its own"
            )
        Registries.RUNS[exp_id] = config
        return config

    @staticmethod
    def available_models() -> list[str]:
        """Names accepted by :meth:`build_module`, plugins included."""
        return available_models()

    @staticmethod
    def available_datasets() -> list[str]:
        """Names accepted by :meth:`get_dataset`, plugins included."""
        return available_datasets()

    @staticmethod
    def build_module(name: str, n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
        """Build a bare nn.Module by name — no profile required.

        Used by the profiler to instantiate models before profiles exist.
        """
        return get_model_builder(name)(n_classes, in_shape)

    @staticmethod
    def get_model(
        name: str, n_classes: int, in_shape: tuple[int, ...], dataset: str
    ) -> ModelSpec:
        """Create a ModelSpec (model + resource profile) by name.

        An unprofiled (model, dataset) still returns a ModelSpec, with every
        resource field left as ``None``. The concurrency estimator reads those
        fields; with none to read it stops estimating and the executors run
        every job at once. Profiling is what makes the layout safe, not what
        makes the tool work.
        """
        key = name.lower()
        profile_key = f"{key}__{dataset.lower()}"
        profile = Registries.profile_for(name, dataset)
        if profile is None:
            Registries._warn_unprofiled(profile_key)
        module = Registries.build_module(name, n_classes, in_shape)
        spec_fields = {
            k: v for k, v in (profile or {}).items() if k in ModelSpec._KNOWN_FIELDS
        }
        return ModelSpec(module, **spec_fields)

    _unprofiled_warned: set[str] = set()

    @staticmethod
    def _warn_unprofiled(profile_key: str) -> None:
        """Warn once per (model, dataset) that its resource profile is missing."""
        if profile_key in Registries._unprofiled_warned:
            return
        Registries._unprofiled_warned.add(profile_key)
        print(
            f"  [WARN] No RAM/VRAM profile for {profile_key!r} on GPU "
            f"{Registries.GPU_KEY!r}: concurrency will not be estimated. "
            f"Cap it by hand with --max-parallel, or measure the profile with "
            f"`fugue profile --filter {profile_key}`."
        )

    @staticmethod
    def pair_key(model: str, dataset: str) -> str:
        """What identifies a (model, dataset) pair: its key in the profiles."""
        return f"{model.lower()}__{dataset.lower()}"

    @staticmethod
    def profile_for(model: str, dataset: str) -> dict[str, float] | None:
        """Resource profile for a (model, dataset) pair, or None if unmeasured."""
        return Registries.PROFILES.get(Registries.pair_key(model, dataset))

    @staticmethod
    def get_dataset(
        name: str,
        root: str | None = None,
        download: bool | None = None,
    ) -> DatasetBundle:
        """
        Load a dataset by name with appropriate transforms.

        Args:
            name: Registered dataset name. ``Registries.available_datasets()``
                lists them, plugins included.
            root: Storage dir. Defaults to ``$FUGUE_DATA_DIR`` and, failing
                that, the repo-level ``data/`` dir — always as an ABSOLUTE
                path, so Ray Tune trials (which chdir to a per-trial working
                directory) find the cached dataset instead of re-downloading it.
            download: Whether the loader may fetch missing data. Defaults to
                the inverse of ``$FUGUE_OFFLINE``. When False, a loader that
                cannot find its data raises naming the path it expected.

        Returns:
            DatasetBundle — a NamedTuple that still unpacks as
            ``(train, test, n_classes, input_shape)``.
        """
        loader = get_dataset_loader(name)
        root_path = Path(root).expanduser().resolve() if root else paths.data_dir()
        if download is None:
            download = paths.downloads_enabled()
        if download:
            # Only create the tree when we may actually populate it; an
            # offline run against a read-only data mount must not try.
            root_path.mkdir(parents=True, exist_ok=True)
        return loader(root_path, download)

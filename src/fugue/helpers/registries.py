"""Experiment registry: configurations, resource profiles, model/dataset access.

Contains:
- MODELS / DATASETS: the model and dataset registries (:class:`~helpers.
  registry.Registry`), with ``register_model`` / ``register_dataset`` for
  plugins. The built-ins are listed by import path, so reading which exist
  imports no torch.
- Registries: experiment definitions, RAM/VRAM profiles
  (``ram_profiles.json``), and the lookup entry points for models and datasets

Architectures live in :mod:`helpers.models`, dataset loaders in
:mod:`helpers.datasets`. Code outside this repository adds its own with the
decorators below, without editing anything here.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from fugue.helpers import paths
from fugue.helpers.registry import PLUGINS_ENV, Registry, load_plugins

if TYPE_CHECKING:
    import torch.nn as nn


class DatasetBundle(NamedTuple):
    """What a dataset loader returns.

    A ``NamedTuple`` so the ``train, test, n_classes, in_shape =
    get_dataset(...)`` unpacking at every call site keeps working, while new
    code can use the field names.

    Fields:
        train: Training split (a ``torch.utils.data.Dataset``)
        test: Evaluation split
        n_classes: Number of classes — repurposed as vocabulary size for
            language-modeling datasets
        in_shape: Per-sample input shape, without the batch dimension
    """

    train: Any
    test: Any
    n_classes: int
    in_shape: tuple[int, ...]


#: A model factory takes the dataset-derived shape info and returns a bare
#: module. Quoted so importing this module costs no torch.
type ModelBuilder = Callable[[int, tuple[int, ...]], nn.Module]
#: A dataset factory takes a storage root and whether it may hit the network.
type DatasetLoader = Callable[[Path, bool], DatasetBundle]

MODELS: Registry[ModelBuilder] = Registry(
    "model",
    hint=f"Register your own with @register_model and point ${PLUGINS_ENV} "
    f"at the module that defines it",
)
DATASETS: Registry[DatasetLoader] = Registry(
    "dataset",
    hint=f"Register your own with @register_dataset and point ${PLUGINS_ENV} "
    f"at the module that defines it",
)


def register_model(name: str) -> Callable[[ModelBuilder], ModelBuilder]:
    """Register a model factory under ``name`` (case-insensitive).

    The factory receives ``(n_classes, in_shape)`` and returns an
    ``nn.Module``. A name already taken, built-in included, raises.
    """
    return MODELS.decorator(name)


def register_dataset(
    name: str, *, downloads: tuple[Download, ...] = ()
) -> Callable[[DatasetLoader], DatasetLoader]:
    """Register a dataset factory under ``name`` (case-insensitive).

    The factory receives ``(root, download)`` and returns a
    :class:`DatasetBundle`. When ``download`` is False the loader must not hit
    the network, and must raise naming the path it expected to find.

    ``downloads`` names files ``fugue prefetch`` fetches into the data
    directory before the loader runs (see :class:`Download`): for a source the
    loader's own library downloads slowly or unreliably. Most datasets need
    none.
    """
    wrap = DATASETS.decorator(name)

    def register(loader: DatasetLoader) -> DatasetLoader:
        registered = wrap(loader)
        if downloads:
            declare_downloads(name, *downloads)
        return registered

    return register


@dataclass(frozen=True)
class Download:
    """A file a dataset needs on disk, where to get it and how to check it.

    ``urls`` are tried in order, so a fast mirror goes first and the official
    source last; the file is only kept if its MD5 matches, so a mirror can be
    slow or gone but never wrong. ``filename`` is relative to the data
    directory, where the loader looks for it.
    """

    filename: str
    md5: str
    urls: tuple[str, ...]


#: Dataset name -> the files ``fugue prefetch`` fetches for it. Data, so
#: reading it costs no import of the loaders.
DOWNLOADS: dict[str, tuple[Download, ...]] = {}


def declare_downloads(name: str, *files: Download) -> None:
    """Say which files ``fugue prefetch`` fetches for dataset ``name``.

    For a dataset registered by import path, which has no decorator to pass
    them to. Declaring twice for one name raises, as registering it does.
    """
    key = DATASETS.key(name)
    if key in DOWNLOADS:
        raise ValueError(f"downloads for dataset {name!r} are already declared")
    DOWNLOADS[key] = tuple(files)


# ── Built-ins ────────────────────────────────────────────────────────────────
# By import path: listing them must not import torch or torchvision.

for _name in ("mlp", "simplecnn", "resnet18", "resnet50"):
    MODELS.register(_name, f"fugue.helpers.models:build_{_name}")

for _name in ("mnist", "cifar10", "cifar100"):
    DATASETS.register(_name, f"fugue.helpers.datasets:load_{_name}")

# cs.toronto.edu, the official source and the one torchvision uses, serves the
# CIFAR tarballs at ~110 kB/s per connection and drops transfers halfway
# (seen: stalled at 108 of 170 MB). HuggingFace hosts byte-identical copies
# (same size, same MD5) that arrive in seconds; torchvision, finding the
# tarball on disk with the right MD5, does not download it again.
declare_downloads(
    "cifar10",
    Download(
        "cifar-10-python.tar.gz",
        "c58f30108f718f92721af3b95e74349a",
        (
            "https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz",
            "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        ),
    ),
)
declare_downloads(
    "cifar100",
    Download(
        "cifar-100-python.tar.gz",
        "eb9058c3a382ffc7106e4002c42a8d85",
        (
            "https://huggingface.co/datasets/xingslong/cifar-100-python/resolve/main/cifar-100-python.tar.gz",
            "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
        ),
    ),
)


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
    _all_profiles: dict[str, dict[str, dict[str, float]]] | None = None

    @property
    def ALL_PROFILES(cls) -> dict[str, dict[str, dict[str, float]]]:
        """Every measured profile, by GPU slug then ``model__dataset``.

        Read on first access rather than at import, so importing this module
        touches no file.
        """
        if cls._all_profiles is None:
            cls._all_profiles = cls._load_json("ram_profiles.json")  # type: ignore[attr-defined]
        return cls._all_profiles

    @ALL_PROFILES.setter
    def ALL_PROFILES(cls, value: dict[str, dict[str, dict[str, float]]]) -> None:
        cls._all_profiles = value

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

            # Plugins first: an experiment a plugin registers is part of the
            # catalogue, and a library caller reading RUNS before anything else
            # looked a name up would otherwise freeze it without them.
            load_plugins()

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
                cls.ALL_PROFILES,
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
            bucket = cls.ALL_PROFILES.get(cls.GPU_KEY, {})
            cls._profiles = {k: v for k, v in bucket.items() if k != HOST_KEY}
        return cls._profiles

    @property
    def HOST(cls) -> dict[str, float]:
        """Host-level measurements for the active GPU's machine (``_host``).

        What the machine costs per process rather than per (model, dataset):
        RAM per DataLoader worker, per Ray actor, Ray's head node. Empty when
        never measured, which leaves every executor that needs one of them
        without an estimate (see ``Dispatcher.missing_profile_fields``).
        """
        if cls._host_profile is None:
            bucket = cls.ALL_PROFILES.get(cls.GPU_KEY, {})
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

    def _resolved_runs(cls) -> dict[str, dict[str, Any]] | None:
        """The experiments, if ``RUNS`` has been resolved; None otherwise."""
        return cls._runs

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
        - get_model(): build_module() for a run, warning when unprofiled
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
        return sorted(MODELS.names())

    @staticmethod
    def available_datasets() -> list[str]:
        """Names accepted by :meth:`get_dataset`, plugins included."""
        return sorted(DATASETS.names())

    @staticmethod
    def build_module(name: str, n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
        """Build a bare nn.Module by name — no profile required.

        Used by the profiler to instantiate models before profiles exist.
        """
        return MODELS.get(name)(n_classes, in_shape)

    @staticmethod
    def get_model(
        name: str, n_classes: int, in_shape: tuple[int, ...], dataset: str
    ) -> nn.Module:
        """Build a model by name for a run on ``dataset``.

        An unprofiled (model, dataset) still builds: it warns once that the
        concurrency estimator has nothing to read, and the executors then run
        every job at once. Profiling is what makes the layout safe, not what
        makes the tool work.
        """
        if Registries.profile_for(name, dataset) is None:
            Registries._warn_unprofiled(Registries.pair_key(name, dataset))
        return Registries.build_module(name, n_classes, in_shape)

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
        loader = DATASETS.get(name)
        root_path = Path(root).expanduser().resolve() if root else paths.data_dir()
        if download is None:
            download = paths.downloads_enabled()
        if download:
            # Only create the tree when we may actually populate it; an
            # offline run against a read-only data mount must not try.
            root_path.mkdir(parents=True, exist_ok=True)
        return loader(root_path, download)

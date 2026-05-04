"""
Model and dataset registries for benchmark experiments.

Contains:
- SimpleCNN: Simple convolutional network for baseline experiments
- Registries: Central registry for experiment configurations, models, and datasets
"""

import warnings

# Suppress NumPy 2.4 deprecation warning triggered by older torchvision CIFAR pickle loader
# The loader calls `dtype(align=0)` instead of `align=False` which raises a VisibleDeprecationWarning.
warnings.filterwarnings("ignore", message=r".*dtype\(\):\s*align should be passed.*")

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T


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
        "ram_mb", "ram_mb_marginal",
        "ram_mb_compiled", "ram_mb_marginal_compiled",
        "ram_mb_ray", "ram_mb_ray_marginal",
        "ram_mb_ray_compiled", "ram_mb_ray_marginal_compiled",
    }

    def __init__(
        self,
        module: nn.Module,
        *,
        vram_mb: float,
        ram_mb: float,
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


class MLP(nn.Module):
    """
    Multi-layer perceptron for tabular regression/classification.
    Architecture: Linear(in→128) → ReLU → Linear(128→64) → ReLU → Linear(64→out).

    Fields:
        in_features: Number of input features
        out_features: Number of output features
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, out_features),
        )

    def forward(self, x):
        return self.net(x)


class LeNet(nn.Module):
    """
    LeNet-5 (LeCun 1998) for MNIST-style 1x28x28 grayscale inputs.

    Architecture:
        Conv2d(c->6, k=5) -> ReLU -> MaxPool 2x2
        Conv2d(6->16, k=5) -> ReLU -> MaxPool 2x2
        Flatten -> Linear(feat_dim->120) -> ReLU
        Linear(120->84) -> ReLU
        Linear(84->n_classes)

    With 1x28x28 input the convolutional feature map is 16x4x4 = 256, giving
    ~44k trainable parameters total.

    Fields:
        in_shape: Input tensor shape as (channels, height, width)
        n_classes: Number of output classification classes
    """

    def __init__(self, in_shape: tuple[int, int, int], n_classes: int):
        super().__init__()
        c, h, w = in_shape

        self.features = nn.Sequential(
            nn.Conv2d(c, 6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            feat_dim = self.features(dummy).view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class SimpleCNN(nn.Module):
    """
    Simple convolutional neural network for baseline experiments. Architecture: Conv2d(c→32) + ReLU + MaxPool, Conv2d(32→64) + ReLU + MaxPool, Flatten + Linear(feat_dim→n_classes).

    Fields:
        in_shape: Input tensor shape as (channels, height, width)
        n_classes: Number of output classification classes
    """

    def __init__(self, in_shape: tuple[int, int, int], n_classes: int):
        super().__init__()
        c, h, w = in_shape

        self.features = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            feat_dim = self.features(dummy).view(1, -1).shape[1]

        self.classifier = nn.Linear(feat_dim, n_classes)

    def forward(self, x):
        """
        Forward pass through the network.

        Fields:
            x: Input tensor of shape (batch_size, channels, height, width)

        Returns:
            Output logits of shape (batch_size, n_classes)
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class Registries:
    """
    Central registry for experiment configurations, models, and datasets.

    RUNS: Dict mapping experiment IDs (E01-E15) to their configurations:
        - dataset: Name of dataset to use
        - model: Name of model architecture
        - type: Experiment type ('ensemble', 'cv', 'hpo')
        - batch_size, epochs, lr, amp: Training hyperparameters
        - notes: Description of the experiment's purpose

    PROFILES: Resource profiles (vram_mb, ram_mb) per model, used by
        the concurrency estimator in ``hardware.estimate_max_parallel``.

    Methods:
        - get_model(): Create ModelSpec wrapping nn.Module + resource profile
        - get_dataset(): Load dataset by name with appropriate transforms
    """

    @staticmethod
    def _load_json(filename: str) -> dict[str, Any]:
        """
        Load a JSON file from the registry directory.

        Args:
            filename: Name of the JSON file to load

        Returns:
            Dictionary containing the parsed JSON data
        """
        p = Path(__file__).parent.parent / "registry" / filename
        if not p.exists():
            raise FileNotFoundError(f"Registry JSON not found: {p}")
        with p.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    RUNS: dict[str, dict[str, Any]] = _load_json("experiments.json")
    PROFILES: dict[str, dict[str, float]] = _load_json("ram_profiles.json")

    @staticmethod
    def get_model(
        name: str, n_classes: int, in_shape: tuple[int, ...], dataset: str
    ) -> ModelSpec:
        """
        Create a model instance by name, wrapped in a ModelSpec that carries its resource profile (vram_mb, ram_mb).

        Args:
            name: Model name ('simplecnn', 'resnet18', 'resnet50', 'mobilenet_v3_small')
            n_classes: Number of output classes
            in_shape: Input tensor shape (C, H, W)
            dataset: Dataset name, used to load ram profile for the model

        Returns:
            ModelSpec wrapping the model with its resource profile
        """
        key = name.lower()
        profile = Registries.PROFILES.get(f"{key}__{dataset.lower()}")
        if profile is None:
            raise ValueError(
                f"Model not supported: {name}. "
                f"Available: {list(Registries.PROFILES.keys())}"
            )

        module: nn.Module
        match key:
            case "mlp":
                (in_features,) = in_shape
                module = MLP(in_features, n_classes)
            case "simplecnn":
                # in_shape is guaranteed to be (C, H, W) for image datasets
                assert (
                    len(in_shape) == 3
                ), f"SimpleCNN requires 3D input shape, got {in_shape}"
                module = SimpleCNN(in_shape, n_classes)
            case "lenet":
                assert (
                    len(in_shape) == 3
                ), f"LeNet requires 3D input shape, got {in_shape}"
                module = LeNet(in_shape, n_classes)
            case "resnet18":
                _r18 = torchvision.models.resnet18(weights=None)
                _r18.fc = nn.Linear(_r18.fc.in_features, n_classes)
                module = _r18
            case "resnet50":
                _r50 = torchvision.models.resnet50(weights=None)
                _r50.fc = nn.Linear(_r50.fc.in_features, n_classes)
                module = _r50
            case "mobilenet_v3_small":
                _mv3 = torchvision.models.mobilenet_v3_small(weights=None)
                _mv3.classifier[-1] = nn.Linear(
                    _mv3.classifier[-1].in_features, n_classes
                )
                module = _mv3
            case _:
                # Should never reach here if PROFILES is in sync
                raise ValueError(f"Model not supported: {name}")

        spec_fields = {k: v for k, v in profile.items() if k in ModelSpec._KNOWN_FIELDS}
        return ModelSpec(module, **spec_fields)

    @staticmethod
    def get_dataset(name: str, root: str = "./data"):
        """
        Load a dataset by name with appropriate transforms.

        Args:
            name: Dataset name ('mnist', 'cifar10', 'cifar100', 'flowers102')
            root: Root directory for dataset storage

        Returns:
            Tuple of (train_dataset, test_dataset, n_classes, input_shape)
        """
        name = name.lower()
        match name:
            case "mnist":
                tfm = T.Compose([T.ToTensor()])
                train = torchvision.datasets.MNIST(
                    root, train=True, download=True, transform=tfm
                )
                test = torchvision.datasets.MNIST(
                    root, train=False, download=True, transform=tfm
                )
                return train, test, 10, (1, 28, 28)
            case "cifar10":
                tfm_train = T.Compose(
                    [
                        T.RandomCrop(32, padding=4),
                        T.RandomHorizontalFlip(),
                        T.ToTensor(),
                    ]
                )
                tfm_test = T.Compose([T.ToTensor()])
                train = torchvision.datasets.CIFAR10(
                    root, train=True, download=True, transform=tfm_train
                )
                test = torchvision.datasets.CIFAR10(
                    root, train=False, download=True, transform=tfm_test
                )
                return train, test, 10, (3, 32, 32)
            case "cifar100":
                tfm_train = T.Compose(
                    [
                        T.RandomCrop(32, padding=4),
                        T.RandomHorizontalFlip(),
                        T.ToTensor(),
                    ]
                )
                tfm_test = T.Compose([T.ToTensor()])
                train = torchvision.datasets.CIFAR100(
                    root, train=True, download=True, transform=tfm_train
                )
                test = torchvision.datasets.CIFAR100(
                    root, train=False, download=True, transform=tfm_test
                )
                return train, test, 100, (3, 32, 32)
            case "flowers102":
                tfm_train = T.Compose(
                    [
                        T.Resize(256),
                        T.RandomResizedCrop(224),
                        T.RandomHorizontalFlip(),
                        T.ToTensor(),
                    ]
                )
                tfm_test = T.Compose(
                    [
                        T.Resize(256),
                        T.CenterCrop(224),
                        T.ToTensor(),
                    ]
                )
                train = torchvision.datasets.Flowers102(
                    root, split="train", download=True, transform=tfm_train
                )
                test = torchvision.datasets.Flowers102(
                    root, split="val", download=True, transform=tfm_test
                )
                return train, test, 102, (3, 224, 224)
            case "cal_housing":
                from sklearn.datasets import fetch_california_housing

                data = fetch_california_housing()
                X = torch.tensor(data.data, dtype=torch.float32)
                y = torch.tensor(data.target, dtype=torch.float32)
                # Standardize features
                X = (X - X.mean(dim=0)) / (X.std(dim=0) + 1e-7)
                ds = torch.utils.data.TensorDataset(X, y)
                return ds, ds, 1, (8,)
        raise ValueError(
            f"Dataset not supported: {name}. "
            f"Available: ['mnist', 'cifar10', 'cifar100', 'flowers102', 'cal_housing']"
        )

"""
Model and dataset registries for benchmark experiments.

Contains:
- SimpleCNN: Simple convolutional network for baseline experiments
- Registries: Central registry for experiment configurations, models, and datasets
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T


class ModelSpec(nn.Module):
    """
    Wrapper that pairs an ``nn.Module`` with the resource profile
    (VRAM / RAM estimates) needed by the concurrency estimator.

    It behaves exactly like the inner module (``forward``, ``parameters``,
    ``to``, ``state_dict``, etc.) so callers that expect ``nn.Module``
    keep working unchanged.
    """

    def __init__(self, module: nn.Module, *, vram_mb: float, ram_mb: float):
        super().__init__()
        self.module = module
        self.vram_mb = vram_mb
        self.ram_mb = ram_mb

    # ---- nn.Module delegation ---- #
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class SimpleCNN(nn.Module):
    """
    Simple convolutional neural network for baseline experiments.

    Architecture:
    - Conv2d(c→32) + ReLU + MaxPool
    - Conv2d(32→64) + ReLU + MaxPool
    - Flatten + Linear(feat_dim→n_classes)
    """

    def __init__(self, in_shape: Tuple[int, int, int], n_classes: int):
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
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class Registries:
    """
    Central registry for experiment configurations, models, and datasets.

    RUNS: Dict mapping experiment IDs (E01-E12) to their configurations:
        - dataset: Name of dataset to use
        - model: Name of model architecture
        - type: Experiment type ('training', 'cv', 'hpo')
        - batch_size, epochs, lr, amp: Training hyperparameters
        - notes: Description of the experiment's purpose

    _PROFILES: Resource profiles (vram_mb, ram_mb) per model, used by
        the concurrency estimator in ``hardware.estimate_max_parallel``.

    Methods:
        - get_model(): Create ModelSpec wrapping nn.Module + resource profile
        - get_dataset(): Load dataset by name with appropriate transforms
    """

    RUNS: Dict[str, Dict[str, object]] = {
        "E01": {
            "dataset": "mnist",
            "model": "simplecnn",
            "type": "training",
            "batch_size": 256,
            "epochs": 3,
            "lr": 1e-3,
            "amp": True,
            "notes": "Sanity check + small model",
        },
        "E02": {
            "dataset": "cifar10",
            "model": "mobilenet_v3_small",
            "type": "cv",
            "batch_size": 256,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "notes": "Lightweight, fast cross-validation, highly parallelizable",
        },
        "E03": {
            "dataset": "cifar10",
            "model": "resnet18",
            "type": "training",
            "batch_size": 128,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "notes": "Representative baseline",
        },
        "E04": {
            "dataset": "cifar100",
            "model": "resnet18",
            "type": "cv",
            "batch_size": 128,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "notes": "More realistic CV (more classes)",
        },
        "E05": {
            "dataset": "cifar10",
            "model": "resnet18",
            "type": "hpo",
            "batch_size": 128,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "search_space": {
                "lr": [1e-4, 3e-4, 1e-3],
                "batch_size": [64, 128],
            },
            "notes": "Pipeline-bound HPO, medium ResNet18 (6 trials = 3×2)",
        },
        "E06": {
            "dataset": "cifar10",
            "model": "resnet50",
            "type": "hpo",
            "batch_size": 64,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "search_space": {
                "lr": [1e-4, 3e-4, 1e-3],
                "batch_size": [32, 64],
            },
            "notes": "Heavy HPO, ResNet50 + small batch to stress GPU (6 trials = 3×2)",
        },
        "E07": {
            "dataset": "flowers102",
            "model": "resnet50",
            "type": "training",
            "batch_size": 32,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "notes": "Edge case (heavy)",
        },
        "E08": {
            "dataset": "cifar100",
            "model": "mobilenet_v3_small",
            "type": "cv",
            "batch_size": 64,
            "epochs": 8,
            "lr": 1e-3,
            "amp": True,
            "notes": "5-fold CV: lightweight model (2.5M) + bs=64 to saturate GPU, folds independent",
        },
        "E09": {
            "dataset": "cifar10",
            "model": "simplecnn",
            "type": "hpo",
            "batch_size": 32,
            "epochs": 10,
            "lr": 1e-3,
            "amp": True,
            "search_space": {
                "lr": [1e-4, 5e-4, 1e-3, 3e-3],
                "batch_size": [32, 64],
            },
            "notes": "HPO minimal SimpleCNN model, many cheap trials (8 trials = 4×2)",
        },
        "E10": {
            "dataset": "cifar10",
            "model": "resnet18",
            "type": "cv",
            "batch_size": 32,
            "epochs": 8,
            "lr": 1e-3,
            "amp": True,
            "notes": "5-fold CV: ResNet18 + bs=32 → GPU util ~25%, folds independent",
        },
        "E11": {
            "dataset": "cifar100",
            "model": "mobilenet_v3_small",
            "type": "hpo",
            "batch_size": 32,
            "epochs": 10,
            "lr": 1e-3,
            "amp": True,
            "search_space": {
                "lr": [1e-4, 3e-4, 1e-3],
                "batch_size": [32, 64, 128],
            },
            "notes": "HPO lightweight MobileNet + long epochs, amortizes overhead (9 trials = 3×3)",
        },
        "E12": {
            "dataset": "cifar100",
            "model": "resnet50",
            "type": "cv",
            "batch_size": 16,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "notes": "5-fold CV: large model but bs=16 → reduces per-job utilization, 5 folds fit in 15GB",
        },
    }

    # Resource profiles: conservative per-job estimates
    # (measured with AMP on, includes activations + gradients)
    # vram_mb = peak GPU memory per process
    # ram_mb  = base process RAM (Python + PyTorch + model), excl. DataLoader workers
    _PROFILES: Dict[str, Dict[str, float]] = {
        "simplecnn": {"vram_mb": 150, "ram_mb": 350},
        "mobilenet_v3_small": {"vram_mb": 300, "ram_mb": 450},
        "resnet18": {"vram_mb": 700, "ram_mb": 550},
        "resnet50": {"vram_mb": 1400, "ram_mb": 700},
    }

    @staticmethod
    def get_model(
        name: str, n_classes: int, in_shape: Tuple[int, int, int]
    ) -> ModelSpec:
        """
        Create a model instance by name, wrapped in a :class:`ModelSpec`
        that carries its resource profile (vram_mb, ram_mb).

        Args:
            name: Model name ('simplecnn', 'resnet18', 'resnet50', 'mobilenet_v3_small')
            n_classes: Number of output classes
            in_shape: Input tensor shape (C, H, W)

        Returns:
            ModelSpec wrapping the model with its resource profile

        Raises:
            ValueError: If *name* is not in the registry.
        """
        key = name.lower()
        profile = Registries._PROFILES.get(key)
        if profile is None:
            raise ValueError(
                f"Model not supported: {name}. "
                f"Available: {list(Registries._PROFILES.keys())}"
            )

        match key:
            case "simplecnn":
                module = SimpleCNN(in_shape, n_classes)
            case "resnet18":
                module = torchvision.models.resnet18(weights=None)
                module.fc = nn.Linear(module.fc.in_features, n_classes)
            case "resnet50":
                module = torchvision.models.resnet50(weights=None)
                module.fc = nn.Linear(module.fc.in_features, n_classes)
            case "mobilenet_v3_small":
                module = torchvision.models.mobilenet_v3_small(weights=None)
                module.classifier[-1] = nn.Linear(
                    module.classifier[-1].in_features, n_classes
                )
            case _:
                # Should never reach here if _PROFILES is in sync
                raise ValueError(f"Model not supported: {name}")

        return ModelSpec(module, **profile)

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
        raise ValueError(
            f"Dataset not supported: {name}. Available: ['mnist', 'cifar10', 'cifar100', 'flowers102']"
        )

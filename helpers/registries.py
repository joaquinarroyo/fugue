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
            nn.Conv2d(c, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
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
    
    RUNS: Dict mapping experiment IDs (E01-E07) to their configurations:
        - dataset: Name of dataset to use
        - model: Name of model architecture
        - type: Experiment type ('training', 'cv', 'hpo')
        - batch_size, epochs, lr, amp: Training hyperparameters
        - notes: Description of the experiment's purpose
    
    Methods:
        - get_model(): Create model instance by name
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
            "notes": "Sanity + modelo chico",
        },
        "E02": {
            "dataset": "cifar10",
            "model": "mobilenet_v3_small",
            "type": "cv",
            "batch_size": 256,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "notes": "CV liviano y rápido, muy paralelizable",
        },
        "E03": {
            "dataset": "cifar10",
            "model": "resnet18",
            "type": "training",
            "batch_size": 128,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "notes": "Baseline representativo",
        },
        "E04": {
            "dataset": "cifar100",
            "model": "resnet18",
            "type": "cv",
            "batch_size": 128,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "notes": "CV más realista (más clases)",
        },
        "E05": {
            "dataset": "cifar10",
            "model": "resnet18",
            "type": "hpo",
            "batch_size": 128,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "notes": "Pipeline-bound + scheduling (Ray/MPS)",
        },
        "E06": {
            "dataset": "cifar10",
            "model": "resnet50",
            "type": "hpo",
            "batch_size": 64,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "notes": "HPO pesado para ver saturación",
        },
        "E07": {
            "dataset": "flowers102",
            "model": "resnet50",
            "type": "training",
            "batch_size": 32,
            "epochs": 5,
            "lr": 1e-3,
            "amp": True,
            "notes": "Caso límite (pesado)",
        },
    }

    @staticmethod
    def get_model(name: str, n_classes: int, in_shape: Tuple[int, int, int]) -> nn.Module:
        """
        Create a model instance by name.
        
        Args:
            name: Model name ('simplecnn', 'resnet18', 'resnet50', 'mobilenet_v3_small')
            n_classes: Number of output classes
            in_shape: Input tensor shape (C, H, W)
            
        Returns:
            Instantiated PyTorch model with output layer sized for n_classes
        """
        name = name.lower()

        if name == "simplecnn":
            return SimpleCNN(in_shape, n_classes)

        if name == "resnet18":
            m = torchvision.models.resnet18(weights=None)
            m.fc = nn.Linear(m.fc.in_features, n_classes)
            return m

        if name == "resnet50":
            m = torchvision.models.resnet50(weights=None)
            m.fc = nn.Linear(m.fc.in_features, n_classes)
            return m

        if name == "mobilenet_v3_small":
            m = torchvision.models.mobilenet_v3_small(weights=None)
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
            return m

        raise ValueError(f"Modelo no soportado: {name}")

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

        if name == "mnist":
            tfm = T.Compose([T.ToTensor()])
            train = torchvision.datasets.MNIST(root, train=True, download=True, transform=tfm)
            test = torchvision.datasets.MNIST(root, train=False, download=True, transform=tfm)
            return train, test, 10, (1, 28, 28)

        if name == "cifar10":
            tfm_train = T.Compose([
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
            ])
            tfm_test = T.Compose([T.ToTensor()])
            train = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=tfm_train)
            test = torchvision.datasets.CIFAR10(root, train=False, download=True, transform=tfm_test)
            return train, test, 10, (3, 32, 32)

        if name == "cifar100":
            tfm_train = T.Compose([
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
            ])
            tfm_test = T.Compose([T.ToTensor()])
            train = torchvision.datasets.CIFAR100(root, train=True, download=True, transform=tfm_train)
            test = torchvision.datasets.CIFAR100(root, train=False, download=True, transform=tfm_test)
            return train, test, 100, (3, 32, 32)

        if name == "flowers102":
            tfm_train = T.Compose([
                T.Resize(256),
                T.RandomResizedCrop(224),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
            ])
            tfm_test = T.Compose([
                T.Resize(256),
                T.CenterCrop(224),
                T.ToTensor(),
            ])
            train = torchvision.datasets.Flowers102(root, split="train", download=True, transform=tfm_train)
            test = torchvision.datasets.Flowers102(root, split="val", download=True, transform=tfm_test)
            return train, test, 102, (3, 224, 224)

        raise ValueError(f"Dataset no soportado: {name}")
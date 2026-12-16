"""Model architectures and their registrations.

Every architecture the benchmark can train lives here, together with the
``build_<name>`` factory that builds it from ``(n_classes, in_shape)``, which
:data:`helpers.registries.MODELS` names by import path.
Adding a model to *this* repository means appending a class and a factory;
adding one from outside means writing the same factory in your own module and
pointing ``$FUGUE_PLUGINS`` at it — see :mod:`helpers.registry`.

A newly registered model still needs a RAM/VRAM profile before the concurrency
estimator will schedule it: ``fugue profile --filter
<model>__<dataset>``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision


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


# shape assertions used to live in a single `match` block; keeping them per
# factory means a wrong dataset/model pairing still fails with the same message.


def build_mlp(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    (in_features,) = in_shape
    return MLP(in_features, n_classes)


def build_simplecnn(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    assert len(in_shape) == 3, f"SimpleCNN requires 3D input shape, got {in_shape}"
    return SimpleCNN(in_shape, n_classes)  # type: ignore[arg-type]


def build_resnet18(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def build_resnet50(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    model = torchvision.models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model

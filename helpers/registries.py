"""
Model and dataset registries for benchmark experiments.

Contains:
- SimpleCNN: Simple convolutional network for baseline experiments
- Registries: Central registry for experiment configurations, models, and datasets
"""

from __future__ import annotations

import warnings

# Suppress NumPy 2.4 deprecation warning triggered by older torchvision CIFAR pickle loader
# The loader calls `dtype(align=0)` instead of `align=False` which raises a VisibleDeprecationWarning.
warnings.filterwarnings("ignore", message=r".*dtype\(\):\s*align should be passed.*")

import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import Dataset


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


class TransformerLM(nn.Module):
    """Encoder-only Transformer for language modeling on WikiText.

    Architecture mirrors the small Transformer described in "Attention Is All
    You Need" (Vaswani et al. 2017): token + positional embeddings, an
    ``nn.TransformerEncoder`` stack, and a tied output projection back to
    vocab size.  Defaults of ``d_model=384, nhead=8, num_layers=6,
    dim_feedforward=1536, vocab_size=6500`` land at ~13M parameters, matching
    the "12M" figure reported in the UnifiedNN paper (Taki et al. 2024).

    Forward signature: ``x (B, S)`` long tensor of token ids → ``(B, S, V)``
    logits.  Loss is computed externally as cross-entropy over flattened
    next-token predictions (see ``language_modeling`` branch in
    ``helpers/training.py``).
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 384,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1536,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        # Tie input and output embeddings (standard practice; reduces params)
        self.head.weight = self.tok_emb.weight

        # Causal mask buffer (registered once; kept on the right device via .to())
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S) int64 token ids
        b, s = x.shape
        pos = torch.arange(s, device=x.device).unsqueeze(0).expand(b, s)
        h = self.tok_emb(x) * math.sqrt(self.d_model) + self.pos_emb(pos)
        mask = self.causal_mask[:s, :s]
        h = self.encoder(h, mask=mask, is_causal=True)
        h = self.norm(h)
        return self.head(h)  # (B, S, V)


class XLMRobertaWrapper(nn.Module):
    """Wrap ``XLMRobertaForSequenceClassification`` to a tensor-pair interface.

    The HuggingFace model expects keyword arguments (``input_ids``,
    ``attention_mask``).  The Tesina training loop passes a single ``x`` to
    ``model(x)``; this wrapper accepts either a tuple ``(input_ids,
    attention_mask)`` or a stacked tensor of shape ``(B, 2, S)`` (the
    convention emitted by ``SST2Dataset``) and unpacks it before delegating
    to the underlying transformer.  Returns logits ``(B, num_labels)``.
    """

    def __init__(self, num_labels: int, model_name: str = "xlm-roberta-base"):
        super().__init__()
        # Lazy import: transformers is a heavy dep only required for E17.
        from transformers import XLMRobertaForSequenceClassification

        self.model = XLMRobertaForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        )

    def forward(self, x):  # x: tuple/list (ids, mask) or tensor (B, 2, S)
        if isinstance(x, (tuple, list)):
            input_ids, attention_mask = x[0], x[1]
        else:
            # Stacked layout from SST2Dataset: (B, 2, S)
            input_ids = x[:, 0, :].long()
            attention_mask = x[:, 1, :].long()
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out.logits


class _CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al. 2018).

    Applies channel attention (avg+max pool over spatial dims → MLP) followed
    by spatial attention (avg+max pool over channels → 7x7 conv).  Output has
    the same shape as input; the module re-weights features in place.
    """

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )
        pad = spatial_kernel // 2
        self.spatial_conv = nn.Conv2d(
            2, 1, kernel_size=spatial_kernel, padding=pad, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        # Channel attention
        avg_c = F.adaptive_avg_pool2d(x, 1).view(b, c)
        max_c = F.adaptive_max_pool2d(x, 1).view(b, c)
        ch_attn = torch.sigmoid(self.mlp(avg_c) + self.mlp(max_c)).view(b, c, 1, 1)
        x = x * ch_attn
        # Spatial attention
        avg_s = x.mean(dim=1, keepdim=True)
        max_s = x.max(dim=1, keepdim=True).values
        sp_attn = torch.sigmoid(self.spatial_conv(torch.cat([avg_s, max_s], dim=1)))
        return x * sp_attn


class VGG16CBAM(nn.Module):
    """VGG16 (torchvision) augmented with CBAM blocks after each pooling stage.

    Five CBAM blocks are inserted after VGG's five MaxPool2d layers.  The
    classifier is replaced to map to ``n_classes`` (Imagenette: 10).
    Parameter count: ~138M (VGG16) + ~0.3M (CBAM modules).

    Pretrained ImageNet weights are loaded when available; on environments
    without internet (sandbox), construction silently falls back to random
    initialization — the paper's wall-clock benchmarks do not depend on
    convergence quality, only on per-step compute cost.
    """

    def __init__(self, n_classes: int):
        super().__init__()
        try:
            weights = torchvision.models.VGG16_Weights.IMAGENET1K_V1
            base = torchvision.models.vgg16(weights=weights)
        except Exception:
            base = torchvision.models.vgg16(weights=None)

        # VGG16 features: split at each MaxPool2d so we can interleave CBAM blocks
        feats = list(base.features)
        new_feats: list[nn.Module] = []
        cbam_channels = [64, 128, 256, 512, 512]  # channel count after each pool
        cbam_idx = 0
        for layer in feats:
            new_feats.append(layer)
            if isinstance(layer, nn.MaxPool2d) and cbam_idx < len(cbam_channels):
                new_feats.append(_CBAM(cbam_channels[cbam_idx]))
                cbam_idx += 1
        self.features = nn.Sequential(*new_feats)
        self.avgpool = base.avgpool
        # Classifier: standard VGG16 head with last layer mapped to n_classes
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ── NLP dataset helpers ──────────────────────────────────────────────────────


class _WordTokenizer:
    """Minimal word-level tokenizer with a fixed-size vocabulary.

    Self-contained (no HF Hub download): build vocabulary from the WikiText
    train split, cap to ``vocab_size`` most-frequent tokens, reserve ``<pad>``
    and ``<unk>``.  Designed so the Transformer LM hits ~12M parameters with a
    moderate vocabulary (e.g. 6500), matching the paper's reported size.
    """

    PAD = 0
    UNK = 1

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.itos: list[str] = ["<pad>", "<unk>"]
        self.stoi: dict[str, int] = {"<pad>": 0, "<unk>": 1}

    def fit(self, lines: list[str]) -> None:
        from collections import Counter

        counter: Counter = Counter()
        for line in lines:
            counter.update(line.split())
        most_common = counter.most_common(self.vocab_size - len(self.itos))
        for tok, _ in most_common:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)

    def encode(self, line: str) -> list[int]:
        return [self.stoi.get(t, self.UNK) for t in line.split()]


class WikiTextLM(Dataset):
    """Sliding-window next-token-prediction dataset over WikiText-2.

    Each item is a pair ``(x, y)`` with ``x = ids[i:i+seq_len]`` and
    ``y = ids[i+1:i+seq_len+1]`` (both shape ``(seq_len,)``, dtype int64).
    The full corpus is concatenated and split into non-overlapping windows
    so one epoch covers the corpus exactly once.
    """

    def __init__(self, ids: torch.Tensor, seq_len: int):
        # Trim to a multiple of seq_len + 1 so every window is complete
        n_windows = (len(ids) - 1) // seq_len
        self.seq_len = seq_len
        self.n_windows = n_windows
        self.ids = ids[: n_windows * seq_len + 1]

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int):
        start = idx * self.seq_len
        x = self.ids[start : start + self.seq_len].long()
        y = self.ids[start + 1 : start + 1 + self.seq_len].long()
        return x, y


class SST2Dataset(Dataset):
    """SST-2 wrapped as ``((input_ids, attention_mask) stacked, label)`` items.

    Tokenization is done eagerly at construction time using the XLM-RoBERTa
    tokenizer (``xlm-roberta-base``).  Each sample is stored as a stacked
    tensor of shape ``(2, max_length)`` so the standard ``(x, y)`` collate
    path keeps working — ``XLMRobertaWrapper`` knows how to split the stack
    back into ids/mask.
    """

    def __init__(self, examples, max_length: int = 128):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
        # ``examples`` is a HF datasets.Dataset; convert to lists eagerly so
        # DataLoader workers don't each re-tokenize from scratch.
        sentences = [ex["sentence"] for ex in examples]
        labels = [int(ex["label"]) for ex in examples]
        enc = tokenizer(
            sentences,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        # Stack ids + mask along a new dim so DataLoader collate works as usual.
        self.x = torch.stack([enc["input_ids"], enc["attention_mask"]], dim=1)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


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

    @staticmethod
    def _resolve_active_gpu_key(
        all_profiles: dict[str, dict[str, dict[str, float]]],
    ) -> str:
        """
        Pick the GPU key whose profiles should be used at runtime.

        Uses ``HardwareInfo.get_gpu_key()`` when CUDA is available; otherwise
        falls back to the first GPU bucket in the JSON so non-GPU contexts
        (CI, static analysis, docs builds) still get a valid flat dict.
        """
        from helpers.hardware import HardwareInfo

        try:
            gpu_key = HardwareInfo.get_gpu_key()
        except Exception:
            return next(iter(all_profiles))
        if gpu_key not in all_profiles:
            available = list(all_profiles)
            raise KeyError(
                f"No profiles for GPU {gpu_key!r}. Available: {available}. "
                f"Run `python -m registry.profile_resources` on this GPU."
            )
        return gpu_key

    RUNS: dict[str, dict[str, Any]] = _load_json("experiments.json")
    ALL_PROFILES: dict[str, dict[str, dict[str, float]]] = _load_json(
        "ram_profiles.json"
    )
    GPU_KEY: str = _resolve_active_gpu_key(ALL_PROFILES)
    PROFILES: dict[str, dict[str, float]] = ALL_PROFILES[GPU_KEY]

    @staticmethod
    def build_module(name: str, n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
        """Build a bare nn.Module by name — no profile required.

        Used by the profiler to instantiate models before profiles exist.
        """
        key = name.lower()
        match key:
            case "mlp":
                (in_features,) = in_shape
                return MLP(in_features, n_classes)
            case "simplecnn":
                assert len(in_shape) == 3, (
                    f"SimpleCNN requires 3D input shape, got {in_shape}"
                )
                return SimpleCNN(in_shape, n_classes)
            case "lenet":
                assert len(in_shape) == 3, (
                    f"LeNet requires 3D input shape, got {in_shape}"
                )
                return LeNet(in_shape, n_classes)
            case "resnet18":
                _r18 = torchvision.models.resnet18(weights=None)
                _r18.fc = nn.Linear(_r18.fc.in_features, n_classes)
                return _r18
            case "resnet50":
                _r50 = torchvision.models.resnet50(weights=None)
                _r50.fc = nn.Linear(_r50.fc.in_features, n_classes)
                return _r50
            case "mobilenet_v3_small":
                _mv3 = torchvision.models.mobilenet_v3_small(weights=None)
                _mv3.classifier[-1] = nn.Linear(
                    _mv3.classifier[-1].in_features, n_classes
                )
                return _mv3
            case "transformer":
                assert len(in_shape) == 1, (
                    f"transformer requires 1D input shape (seq_len,), got {in_shape}"
                )
                return TransformerLM(vocab_size=n_classes, seq_len=in_shape[0])
            case "xlm_roberta":
                return XLMRobertaWrapper(num_labels=n_classes)
            case "vgg16_cbam":
                assert len(in_shape) == 3, (
                    f"vgg16_cbam requires 3D input shape, got {in_shape}"
                )
                return VGG16CBAM(n_classes)
            case _:
                raise ValueError(f"Model not supported: {name!r}")

    @staticmethod
    def get_model(
        name: str, n_classes: int, in_shape: tuple[int, ...], dataset: str
    ) -> ModelSpec:
        """Create a ModelSpec (model + resource profile) by name.

        Requires a RAM/VRAM profile for this GPU. Use ``build_module()`` when
        the profile is not yet available (e.g. during profiling).
        """
        key = name.lower()
        profile_key = f"{key}__{dataset.lower()}"
        profile = Registries.PROFILES.get(profile_key)
        if profile is None:
            raise ValueError(
                f"No RAM/VRAM profile for '{profile_key}' on GPU '{Registries.GPU_KEY}'. "
                f"Run: python -m registry.profile_resources --filter {profile_key}\n"
                f"Profiled on this GPU: {list(Registries.PROFILES.keys())}"
            )
        module = Registries.build_module(name, n_classes, in_shape)
        spec_fields = {k: v for k, v in profile.items() if k in ModelSpec._KNOWN_FIELDS}
        return ModelSpec(module, **spec_fields)

    @staticmethod
    def get_dataset(name: str, root: str | None = None):
        """
        Load a dataset by name with appropriate transforms.

        Args:
            name: Dataset name ('mnist', 'cifar10', 'cifar100', 'flowers102')
            root: Dataset storage dir. Defaults to the repo-level ``data/`` dir
                as an ABSOLUTE path, so Ray Tune trials — which chdir to a
                per-trial working directory — find the cached dataset instead of
                re-downloading it (the real cause of the HPO throughput collapse).

        Returns:
            Tuple of (train_dataset, test_dataset, n_classes, input_shape)
        """
        if root is None:
            root = str((Path(__file__).parent.parent / "data").resolve())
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
            case "wikitext":
                # WikiText-2 raw via HF datasets, word-level tokenizer to keep
                # vocabulary small (~6.5k after capping by frequency) so the
                # 6-layer/512-dim Transformer lands near the 12M-param target.
                from datasets import load_dataset

                seq_len = 128
                vocab_size = 6500
                cache_root = os.path.join(root, "hf_cache")
                os.makedirs(cache_root, exist_ok=True)
                ds_train = load_dataset(
                    "Salesforce/wikitext",
                    "wikitext-2-raw-v1",
                    split="train",
                    cache_dir=cache_root,
                )
                ds_test = load_dataset(
                    "Salesforce/wikitext",
                    "wikitext-2-raw-v1",
                    split="test",
                    cache_dir=cache_root,
                )
                tok = _WordTokenizer(vocab_size)
                tok.fit([ex["text"] for ex in ds_train if ex["text"].strip()])

                def _to_ids(split) -> torch.Tensor:
                    out: list[int] = []
                    for ex in split:
                        line = ex["text"]
                        if not line.strip():
                            continue
                        out.extend(tok.encode(line))
                    return torch.tensor(out, dtype=torch.long)

                train = WikiTextLM(_to_ids(ds_train), seq_len)
                test = WikiTextLM(_to_ids(ds_test), seq_len)
                # Returned ``n_classes`` is repurposed as vocab size for LM.
                return train, test, vocab_size, (seq_len,)
            case "sst2":
                from datasets import load_dataset

                cache_root = os.path.join(root, "hf_cache")
                os.makedirs(cache_root, exist_ok=True)
                raw = load_dataset("nyu-mll/glue", "sst2", cache_dir=cache_root)
                # GLUE SST-2's "test" split is unlabeled (label=-1); use the
                # validation split for evaluation as is standard practice.
                train = SST2Dataset(raw["train"])
                test = SST2Dataset(raw["validation"])
                # in_shape carries the tokenized layout: (2 channels = ids+mask, seq_len)
                return train, test, 2, (2, 128)
            case "imagenette":
                # Imagenette: 10-class subset of ImageNet from fastai.
                # HF Hub `frgfm/imagenette` dataset uses Python loading scripts
                # that recent versions of `datasets` rejected as deprecated;
                # we download the fastai tarball directly and use torchvision's
                # ImageFolder, which is the native layout of the extracted data.
                import tarfile
                import urllib.request

                URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
                target_dir = os.path.join(root, "imagenette2-320")
                tar_path = os.path.join(root, "imagenette2-320.tgz")

                if not os.path.isdir(target_dir):
                    os.makedirs(root, exist_ok=True)
                    if not os.path.isfile(tar_path):
                        urllib.request.urlretrieve(URL, tar_path)
                    with tarfile.open(tar_path, "r:gz") as tar:
                        tar.extractall(path=root)

                imagenet_mean = (0.485, 0.456, 0.406)
                imagenet_std = (0.229, 0.224, 0.225)
                tfm_train = T.Compose(
                    [
                        T.Resize(256),
                        T.RandomResizedCrop(224),
                        T.RandomHorizontalFlip(),
                        T.ToTensor(),
                        T.Normalize(imagenet_mean, imagenet_std),
                    ]
                )
                tfm_test = T.Compose(
                    [
                        T.Resize(256),
                        T.CenterCrop(224),
                        T.ToTensor(),
                        T.Normalize(imagenet_mean, imagenet_std),
                    ]
                )

                train = torchvision.datasets.ImageFolder(
                    os.path.join(target_dir, "train"), transform=tfm_train
                )
                test = torchvision.datasets.ImageFolder(
                    os.path.join(target_dir, "val"), transform=tfm_test
                )
                return train, test, 10, (3, 224, 224)
        raise ValueError(
            f"Dataset not supported: {name}. "
            f"Available: ['mnist', 'cifar10', 'cifar100', 'flowers102', 'cal_housing', "
            f"'wikitext', 'sst2', 'imagenette']"
        )

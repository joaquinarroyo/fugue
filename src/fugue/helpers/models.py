"""Model architectures and their registrations.

Every architecture the benchmark can train lives here, together with the
``@register_model`` factory that builds it from ``(n_classes, in_shape)``.
Adding a model to *this* repository means appending a class and a factory;
adding one from outside means writing the same factory in your own module and
pointing ``$FUGUE_PLUGINS`` at it — see :mod:`helpers.extensions`.

A newly registered model still needs a RAM/VRAM profile before the concurrency
estimator will schedule it: ``fugue profile --filter
<model>__<dataset>``.
"""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from fugue.helpers import paths
from fugue.helpers.extensions import register_model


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
        # The tied matrix starts uniform in ±0.1, as in PyTorch's word language
        # model. nn.Embedding's N(0, 1), scaled by sqrt(d_model) on the way in
        # and reused as the output head, started the logits at ~20 sigma: an
        # initial loss of 160 against ln(6500) = 8.8.
        nn.init.uniform_(self.tok_emb.weight, -0.1, 0.1)

        # Causal mask buffer (registered once; kept on the right device via .to())
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S) int64 token ids
        b, s = x.shape
        pos = torch.arange(s, device=x.device).unsqueeze(0).expand(b, s)
        h = self.tok_emb(x) * math.sqrt(self.d_model) + self.pos_emb(pos)
        mask = cast(torch.Tensor, self.causal_mask)[:s, :s]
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

        # Pretrained weights are a download too. Offline mode has to cover them
        # or `FUGUE_OFFLINE=1` is only half true: the dataset would come
        # from disk and the checkpoint would still go to the network.
        from fugue.helpers.datasets import _hf_offline

        with _hf_offline(paths.offline()):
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

    Pretrained ImageNet weights are loaded when available; when the download
    fails, construction falls back to random initialization — the paper's
    wall-clock benchmarks do not depend on convergence quality, only on
    per-step compute cost.  The fallback is announced rather than silent: two
    runs of the "same" experiment that differ in initialisation would otherwise
    be indistinguishable in the results.  Under ``$FUGUE_OFFLINE`` the
    random path is taken deliberately, with no download attempted.
    """

    def __init__(self, n_classes: int):
        super().__init__()
        if paths.offline():
            print(
                "[vgg16_cbam] offline: using random initialisation "
                "(no pretrained ImageNet weights)."
            )
            base = torchvision.models.vgg16(weights=None)
        else:
            try:
                weights = torchvision.models.VGG16_Weights.IMAGENET1K_V1
                base = torchvision.models.vgg16(weights=weights)
            except Exception as exc:
                print(
                    f"[vgg16_cbam] pretrained weights unavailable ({exc}); "
                    f"falling back to random initialisation."
                )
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


# ── Built-in model registrations ─────────────────────────────────────────────
# Each factory takes (n_classes, in_shape) and returns a bare nn.Module.  The
# shape assertions used to live in a single `match` block; keeping them per
# factory means a wrong dataset/model pairing still fails with the same message.


@register_model("mlp")
def _build_mlp(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    (in_features,) = in_shape
    return MLP(in_features, n_classes)


@register_model("simplecnn")
def _build_simplecnn(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    assert len(in_shape) == 3, f"SimpleCNN requires 3D input shape, got {in_shape}"
    return SimpleCNN(in_shape, n_classes)  # type: ignore[arg-type]


@register_model("lenet")
def _build_lenet(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    assert len(in_shape) == 3, f"LeNet requires 3D input shape, got {in_shape}"
    return LeNet(in_shape, n_classes)  # type: ignore[arg-type]


@register_model("resnet18")
def _build_resnet18(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


@register_model("resnet50")
def _build_resnet50(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    model = torchvision.models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


@register_model("mobilenet_v3_small")
def _build_mobilenet_v3_small(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    model = torchvision.models.mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, n_classes)
    return model


@register_model("transformer")
def _build_transformer(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    assert len(in_shape) == 1, (
        f"transformer requires 1D input shape (seq_len,), got {in_shape}"
    )
    # ``n_classes`` carries the vocabulary size for language-modeling datasets.
    return TransformerLM(vocab_size=n_classes, seq_len=in_shape[0])


@register_model("xlm_roberta")
def _build_xlm_roberta(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    return XLMRobertaWrapper(num_labels=n_classes)


@register_model("vgg16_cbam")
def _build_vgg16_cbam(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    assert len(in_shape) == 3, f"vgg16_cbam requires 3D input shape, got {in_shape}"
    return VGG16CBAM(n_classes)

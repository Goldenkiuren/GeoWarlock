"""The three classifiers compared in the project.

All three put the same MLP head (Linear 512 -> ReLU -> Dropout 0.5 -> Linear)
on top of a Vision Transformer backbone. Attribute names (`vit`, `backbone`,
`head`) match the released checkpoints, so don't rename them.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

DINOV2_REPO = "facebookresearch/dinov2"
DINOV2_MODEL = "dinov2_vitb14"
DINOV2_DIM = 768


def classification_head(input_dim: int, num_classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, num_classes),
    )


class ViTCityClassifier(nn.Module):
    """ViT-B/16 pretrained on ImageNet-1k, fully fine-tuned."""

    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vit = models.vit_b_16(weights=weights)
        self.vit.heads = classification_head(self.vit.heads.head.in_features, num_classes)

    def forward(self, x):
        return self.vit(x)


class DinoV2CityClassifier(nn.Module):
    """DINOv2 ViT-B/14 backbone, either frozen (linear probing) or fine-tuned."""

    def __init__(self, num_classes: int, freeze_backbone: bool, pretrained: bool = True):
        super().__init__()
        with warnings.catch_warnings():
            # DINOv2 warns when the optional xFormers library is missing, then falls back
            # to standard PyTorch attention, which gives the same results.
            warnings.filterwarnings("ignore", message="xFormers is not available",
                                    category=UserWarning)
            self.backbone = torch.hub.load(
                DINOV2_REPO, DINOV2_MODEL, pretrained=pretrained, trust_repo=True,
                verbose=False,
            )
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        self.head = classification_head(DINOV2_DIM, num_classes)

    def forward(self, x):
        return self.head(self.backbone(x))


@dataclass(frozen=True)
class ModelSpec:
    """How each model is built and the hyperparameters it was trained with."""

    label: str
    checkpoint: str
    batch_size: int
    weight_decay: float
    num_workers: int
    lr: float
    backbone_lr: float | None = None  # differential LR, when set
    compile: bool = False


MODEL_SPECS = {
    "vit": ModelSpec(
        label="ViT-B/16",
        checkpoint="best_models/vit16_best.pth",
        batch_size=128, lr=1e-4, weight_decay=1e-3, num_workers=12, compile=True,
    ),
    "dino-frozen": ModelSpec(
        label="DINOv2 frozen",
        checkpoint="best_models/frozen_dinov2_best.pth",
        batch_size=128, lr=1e-3, weight_decay=1e-3, num_workers=12,
    ),
    "dino-tuned": ModelSpec(
        label="DINOv2 fine-tuned",
        checkpoint="best_models/dinov2_best.pth",
        batch_size=32, lr=1e-4, backbone_lr=5e-6, weight_decay=1e-2, num_workers=8,
    ),
}


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name == "vit":
        return ViTCityClassifier(num_classes, pretrained=pretrained)
    if name == "dino-frozen":
        return DinoV2CityClassifier(num_classes, freeze_backbone=True, pretrained=pretrained)
    if name == "dino-tuned":
        return DinoV2CityClassifier(num_classes, freeze_backbone=False, pretrained=pretrained)
    raise ValueError(f"Unknown model {name!r}. Choose from: {', '.join(MODEL_SPECS)}")


def load_model(
    name: str, num_classes: int, checkpoint: str | Path | None = None, device="cpu"
) -> nn.Module:
    """Build a model and load trained weights into it, ready for inference."""
    path = Path(checkpoint or MODEL_SPECS[name].checkpoint)
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. See 'Install' in the README to download it."
        )
    # Pretrained weights would be overwritten anyway, so don't download them.
    model = build_model(name, num_classes, pretrained=False)
    state_dict = torch.load(path, map_location=device, weights_only=True)
    # Checkpoints saved from a torch.compile'd model have this prefix on every key.
    state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    return model.to(device).eval()

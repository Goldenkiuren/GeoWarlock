"""Train one of the three models on MSLS.

    geowarlock-train --model dino-frozen --data-dir data

Each model uses the hyperparameters its released checkpoint was trained with (see
MODEL_SPECS). Every epoch is checkpointed to --output-dir, and the epoch with
the best validation accuracy is also saved as <model>_best.pth.
"""

import argparse
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from geowarlock.cities import CITIES
from geowarlock.data import CityDataset, create_splits, train_transform, val_transform
from geowarlock.models import MODEL_SPECS, build_model


def balanced_sampler(labels) -> WeightedRandomSampler:
    """Sample every city equally often by weighting each image 1 / (images in its city)."""
    counts = Counter(labels)
    weights = [1.0 / counts[label] for label in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def make_optimizer(name: str, model: nn.Module) -> torch.optim.Optimizer:
    spec = MODEL_SPECS[name]
    if spec.backbone_lr is not None:
        # Differential LR: nudge the pretrained backbone, train the head faster.
        groups = [
            {"params": model.backbone.parameters(), "lr": spec.backbone_lr},
            {"params": model.head.parameters(), "lr": spec.lr},
        ]
        return torch.optim.AdamW(groups, weight_decay=spec.weight_decay)
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=spec.lr, weight_decay=spec.weight_decay)


def run_epoch(model, loader, device, criterion=None, optimizer=None, scaler=None, desc=""):
    """One pass over `loader`. Trains when an optimizer is given. Returns accuracy in %."""
    training = optimizer is not None
    model.train(training)
    correct = total = 0
    progress = tqdm(loader, desc=desc, leave=False)
    with torch.set_grad_enabled(training):
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad()
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
            progress.set_postfix(acc=f"{100 * correct / total:.1f}%")
    return 100 * correct / total


def main():
    parser = argparse.ArgumentParser(description="Train a city classifier on MSLS.")
    parser.add_argument("--model", choices=MODEL_SPECS, required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int,
                        help="Defaults to the value the checkpoint was trained with")
    parser.add_argument("--workers", type=int, help="DataLoader workers")
    parser.add_argument("--no-spatial-split", action="store_true",
                        help="Split by sequence instead of by GPS cluster")
    args = parser.parse_args()

    spec = MODEL_SPECS[args.model]
    batch_size = args.batch_size or spec.batch_size
    workers = args.workers if args.workers is not None else spec.num_workers
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    train_x, train_y, val_x, val_y, class_names = create_splits(
        args.data_dir, spatial=not args.no_spatial_split
    )
    print(f"{len(train_x)} training images, {len(val_x)} validation images")
    if class_names != CITIES:
        print("Warning: the cities found differ from geowarlock.cities.CITIES, so the "
              "app and evaluation scripts will mislabel this model's predictions.")

    loader_args = dict(batch_size=batch_size, num_workers=workers, pin_memory=True,
                       persistent_workers=workers > 0)
    train_loader = DataLoader(CityDataset(train_x, train_y, train_transform),
                              sampler=balanced_sampler(train_y), **loader_args)
    val_loader = DataLoader(CityDataset(val_x, val_y, val_transform), shuffle=False,
                            **loader_args)

    model = build_model(args.model, len(class_names)).to(device)
    optimizer = make_optimizer(args.model, model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    # Save from the uncompiled module so checkpoint keys stay clean.
    forward_model = torch.compile(model) if spec.compile else model

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training {spec.label} on {device} (batch size {batch_size})")
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        desc = f"Epoch {epoch}/{args.epochs}"
        train_acc = run_epoch(forward_model, train_loader, device, criterion, optimizer,
                              scaler, desc=f"{desc} train")
        scheduler.step()
        val_acc = run_epoch(forward_model, val_loader, device, desc=f"{desc} val")
        print(f"{desc}: train {train_acc:.1f}% | val {val_acc:.1f}%")

        torch.save(model.state_dict(), output_dir / f"{args.model}_epoch{epoch}.pth")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), output_dir / f"{args.model}_best.pth")
            print(f"  new best, saved {output_dir / f'{args.model}_best.pth'}")


if __name__ == "__main__":
    main()

"""Teach GeoWarlock new cities from your own photos.

The frozen DINOv2 model never changes its backbone, only the small head on top, so
a new head can learn extra cities in seconds instead of hours:

1. Each of your photos goes through the backbone as 10 views (five crops, each also
   mirrored); the 768-number feature of each view is kept.
2. A sample of features from the original 28 cities' training images (the
   "feature bank", best_models/msls_features.pth) keeps the old cities in play.
3. The trained head gets one new output per city. Only those new outputs are
   trained, on both, so the 28 old cities score exactly what they did before.
   One photo in five per city is held back to measure how well it learned.

The result is a model that knows 28 + N cities, saved in custom_models/.

    geowarlock-add-cities my_photos/        # one subfolder per city, 5+ photos each

A city's location for the map comes from the photos' GPS tags, or from an optional
cities.json in the folder: {"porto-alegre": {"name": "Porto Alegre", "lat": -30.03,
"lon": -51.23}}.
"""

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms
from torchvision.transforms import functional as TF

from geowarlock.cities import CITIES
from geowarlock.data import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from geowarlock.models import DINOV2_DIM, classification_head
from geowarlock.photos import city_names, find_images, normalize, open_image, slug

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_BANK = REPO_ROOT / "best_models" / "msls_features.pth"
CUSTOM_DIR = REPO_ROOT / "custom_models"
MIN_PHOTOS = 5
MAX_NEW_CITIES = 12
FORMAT_VERSION = 1

_normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)


class CustomCityClassifier(nn.Module):
    """The frozen DINOv2 backbone (shared, never trained) with a head for 28 + N cities."""

    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        return self.head(self.backbone(x))


@torch.no_grad()
def photo_features(backbone: nn.Module, image, device) -> torch.Tensor:
    """Backbone features of a photo's 10 views (five crops, plain and mirrored): [10, 768]."""
    crops = TF.five_crop(TF.resize(image.convert("RGB"), 256), IMG_SIZE)
    views = [_normalize(TF.to_tensor(c)) for c in crops]
    batch = torch.stack(views + [TF.hflip(v) for v in views]).to(device)
    return backbone(batch).float().cpu()


def load_bank(path: Path = FEATURE_BANK) -> tuple[torch.Tensor, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Feature bank not found: {path}. See 'Install' in the README to download it."
        )
    bank = torch.load(path, map_location="cpu", weights_only=True)
    if list(bank["cities"]) != CITIES:
        raise ValueError(f"{path} was built for different cities")
    return bank["features"].float(), bank["labels"].long()


def _new_outputs(base_head: dict, hidden: torch.Tensor, labels: torch.Tensor, n_new: int,
                 seed: int, steps: int = 600, batch_size: int = 256) -> tuple:
    """Train only the new cities' rows of the head's last layer.

    The rest of the head stays exactly as trained on 233k images, so the 28 old
    cities score what they always did; the feature bank teaches the new rows to
    stay quiet on photos of the old cities. `hidden` is the head's 512-number
    layer for every training feature. Returns (weight, bias) of the new rows.
    """
    generator = torch.Generator().manual_seed(seed)
    old_w, old_b = base_head["3.weight"], base_head["3.bias"]
    weight = nn.Parameter(torch.randn(n_new, old_w.shape[1], generator=generator) * 0.01)
    bias = nn.Parameter(old_b.mean().repeat(n_new).clone())
    old_logits = hidden @ old_w.T + old_b
    counts = torch.bincount(labels).float()
    sample_weights = (1.0 / counts)[labels]  # every city equally likely in a batch
    optimizer = torch.optim.AdamW([weight, bias], lr=1e-2, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(steps):
        idx = torch.multinomial(sample_weights, batch_size, replacement=True,
                                generator=generator)
        logits = torch.cat([old_logits[idx], hidden[idx] @ weight.T + bias], dim=1)
        optimizer.zero_grad()
        loss_fn(logits, labels[idx]).backward()
        optimizer.step()
    return weight.detach(), bias.detach()


def _hidden(base_head: dict, features: torch.Tensor) -> torch.Tensor:
    """The head's first layer (Linear + ReLU) for a batch of backbone features."""
    return torch.relu(features @ base_head["0.weight"].T + base_head["0.bias"])


def _full_head(base_head: dict, weight: torch.Tensor, bias: torch.Tensor) -> nn.Sequential:
    head = classification_head(DINOV2_DIM, len(CITIES) + len(weight))
    state = {key: value.clone() for key, value in base_head.items()}
    state["3.weight"] = torch.cat([base_head["3.weight"], weight])
    state["3.bias"] = torch.cat([base_head["3.bias"], bias])
    head.load_state_dict(state)
    return head.eval()


def train_new_cities(base_head: dict, bank: tuple[torch.Tensor, torch.Tensor],
                     photos: dict[str, list[torch.Tensor]], seed: int = 0):
    """Train a 28 + N head. `photos` maps each new city id to per-photo [10, 768] features.

    Returns (head state_dict, holdout): holdout maps each new city to
    [right, total] on its held-back photos (judged on the averaged 10 views, the
    same way predictions are made).
    """
    new = list(photos)
    if not new:
        raise ValueError("no new cities")
    # The head is tiny, so it trains on the CPU whatever device the backbone is on.
    base_head = {key: value.detach().cpu() for key, value in base_head.items()}
    bank_x, bank_y = bank
    train_x, train_y, held, everything_x, everything_y = [], [], [], [], []
    for i, city in enumerate(new):
        label = len(CITIES) + i
        order = list(range(len(photos[city])))
        random.Random(f"{seed}:{city}").shuffle(order)  # same split whatever the city order
        held_back = set(order[::5])  # one photo in five
        for j, views in enumerate(photos[city]):
            everything_x.append(views)
            everything_y += [label] * len(views)
            if j in held_back:
                held.append((views, label))
            else:
                train_x.append(views)
                train_y += [label] * len(views)

    bank_hidden = _hidden(base_head, bank_x)

    def fit(xs, ys, seed_offset):
        hidden = torch.cat([bank_hidden, _hidden(base_head, torch.cat(xs))])
        labels = torch.cat([bank_y, torch.tensor(ys, dtype=torch.long)])
        weight, bias = _new_outputs(base_head, hidden, labels, len(new), seed + seed_offset)
        return _full_head(base_head, weight, bias)

    # Measure on held-back photos, then train the final head on all of them.
    trial = fit(train_x, train_y, 0)
    holdout = {city: [0, 0] for city in new}
    with torch.no_grad():
        for views, label in held:
            guess = trial(views).softmax(1).mean(0).argmax().item()
            score = holdout[new[label - len(CITIES)]]
            score[0] += int(guess == label)
            score[1] += 1
    final = fit(everything_x, everything_y, 1)
    return final.state_dict(), holdout


def check_new_city(city_id: str, name: str) -> None:
    """Refuse a new city that is already one of the 28 (under any of its names)."""
    known = city_names()
    for text in (city_id, name):
        if normalize(text) in known:
            raise ValueError(f"{name} is already one of the 28 cities")


def save_custom(name: str, new_cities: dict[str, dict], head_state: dict, holdout: dict,
                directory: Path = CUSTOM_DIR) -> Path:
    """Save a custom model as custom_models/<name>.pth.

    new_cities maps each new city id to {"name", "lat", "lon"} (lat/lon may be None).
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{slug(name) or 'my-cities'}.pth"
    torch.save({
        "version": FORMAT_VERSION, "name": name, "classes": CITIES + list(new_cities),
        "new_cities": new_cities, "holdout": holdout, "head": head_state,
    }, path)
    return path


def custom_key(path: Path) -> str:
    return f"custom-{path.stem}"


def load_custom(path: Path, backbone: nn.Module) -> tuple[nn.Module, dict]:
    """A saved custom model on the given (frozen DINOv2) backbone, plus its description."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("version") != FORMAT_VERSION:
        raise ValueError(f"{path} isn't a GeoWarlock custom model")
    head = classification_head(DINOV2_DIM, len(data["classes"]))
    head.load_state_dict(data["head"])
    device = next(backbone.parameters()).device
    model = CustomCityClassifier(backbone, head.to(device)).eval()
    info = {"key": custom_key(path), "path": path, "name": data["name"],
            "classes": list(data["classes"]), "new_cities": data["new_cities"],
            "holdout": data["holdout"]}
    return model, info


def list_custom(directory: Path = CUSTOM_DIR) -> list[Path]:
    return sorted(directory.glob("*.pth")) if directory.is_dir() else []


def pretty_name(folder: str) -> str:
    """A folder name as a place name: "porto-alegre" -> "Porto Alegre"."""
    words = folder.replace("_", " ").replace("-", " ").split()
    return " ".join(w if w.isupper() else w.capitalize() for w in words) or folder


def mean_location(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    if not points:
        return None
    return (round(sum(p[0] for p in points) / len(points), 4),
            round(sum(p[1] for p in points) / len(points), 4))


def main():
    from geowarlock.evaluate import street_view_accuracy
    from geowarlock.models import load_model
    from geowarlock.predict import default_device

    parser = argparse.ArgumentParser(
        description="Teach the frozen DINOv2 model new cities from folders of photos.")
    parser.add_argument("folder", type=Path, help="one subfolder of photos per new city")
    parser.add_argument("--name", help="name of the new model (default: the folder's name)")
    parser.add_argument("--no-check", action="store_true",
                        help="skip re-checking the 28 cities on test_images/")
    args = parser.parse_args()

    if not args.folder.is_dir():
        raise SystemExit(f"{args.folder} is not a folder")
    overrides_file = args.folder / "cities.json"
    overrides = json.loads(overrides_file.read_text()) if overrides_file.is_file() else {}
    subfolders = sorted(d for d in args.folder.iterdir() if d.is_dir()
                        and not d.name.startswith("."))
    if not subfolders:
        raise SystemExit(f"Put one subfolder of photos per city in {args.folder}/")
    if len(subfolders) > MAX_NEW_CITIES:
        raise SystemExit(f"At most {MAX_NEW_CITIES} new cities at a time")

    device = default_device()
    print(f"Loading DINOv2 frozen on {device}...")
    base = load_model("dino-frozen", len(CITIES), device=device)
    bank = load_bank()

    photos, new_cities = {}, {}
    for folder in subfolders:
        city = slug(folder.name)
        extra = overrides.get(city, {})
        name = extra.get("name") or pretty_name(folder.name)
        try:
            check_new_city(city, name)
        except ValueError as error:
            raise SystemExit(str(error)) from None
        images, _ = find_images([folder])
        if len(images) < MIN_PHOTOS:
            raise SystemExit(f"{folder.name}: {len(images)} photos, need at least {MIN_PHOTOS}")
        features, points = [], []
        for path in images:
            try:
                image = open_image(path)
            except OSError:
                print(f"  skipped {path.name}: not an image")
                continue
            if image.info.get("gps"):
                points.append(image.info["gps"])
            features.append(photo_features(base.backbone, image, device))
        location = ((extra["lat"], extra["lon"]) if {"lat", "lon"} <= extra.keys()
                    else mean_location(points))
        photos[city] = features
        new_cities[city] = {"name": name, "lat": location and location[0],
                            "lon": location and location[1]}
        where = (f"at {location[0]:.2f}, {location[1]:.2f}" if location
                 else "no location (it won't appear on the map)")
        print(f"  {name}: {len(features)} photos, {where}")

    print("Training the new head...")
    head_state, holdout = train_new_cities(base.head.state_dict(), bank, photos)
    path = save_custom(args.name or pretty_name(args.folder.name), new_cities,
                       head_state, holdout)
    print("\nHeld-back photos guessed right:")
    for city, (right, total) in holdout.items():
        print(f"  {new_cities[city]['name']:<15} {right}/{total}")

    test_dir = REPO_ROOT / "test_images"
    if not args.no_check and test_dir.is_dir():
        model, info = load_custom(path, base.backbone)
        right, total = street_view_accuracy(model, info["classes"], test_dir, device)
        print(f"\nThe 28 cities on test_images/: {right}/{total} = {right / total:.1%} "
              f"(DINOv2 frozen alone: 73.6%)")
    print(f"\nSaved {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}. "
          "geowarlock-web shows it as an extra model.")


if __name__ == "__main__":
    main()


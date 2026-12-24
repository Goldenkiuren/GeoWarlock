"""Predict the city of one or more images from the command line.

    geowarlock-predict photo.jpg
    geowarlock-predict my_photos/ --model vit --top 5
    geowarlock-predict photo.jpg --model custom_models/amman-nairobi.pth
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from geowarlock.cities import CITIES, display_name
from geowarlock.data import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from geowarlock.models import MODEL_SPECS, load_model
from geowarlock.photos import find_images, open_image

_to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
_five_crop = transforms.Compose([transforms.Resize(256), transforms.FiveCrop(IMG_SIZE)])
MODEL_HELP = (f"{', '.join(MODEL_SPECS)} (default: dino-frozen), or a custom model file "
              "made by geowarlock-add-cities")


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def city_probabilities(model, image: Image.Image, device) -> torch.Tensor:
    """Class probabilities for one image, with test-time augmentation.

    The image is resized to 256 px on its short side and cut into five 224 px
    crops (four corners and center). The softmax outputs of the five crops are
    averaged, so the prediction sees the whole scene, not only its center.
    """
    crops = _five_crop(image.convert("RGB"))
    batch = torch.stack([_to_tensor(c) for c in crops]).to(device)
    return torch.softmax(model(batch), dim=1).mean(dim=0).cpu()


def top_k(probs: torch.Tensor, k: int = 3, classes: list[str] = CITIES) -> list[tuple[str, float]]:
    values, indices = torch.topk(probs, min(k, len(classes)))
    return [(classes[i], p) for i, p in zip(indices.tolist(), values.tolist())]


def load_for_inference(name: str, checkpoint: str | None, device):
    """One of the three models, or a custom model file.

    Returns (model, classes, label, names): `names` maps the new cities of a custom
    model to their display names (empty for the three built-in models).
    """
    if name in MODEL_SPECS:
        model = load_model(name, len(CITIES), checkpoint, device)
        return model, CITIES, MODEL_SPECS[name].label, {}
    path = Path(name)
    if path.suffix != ".pth" or not path.is_file():
        raise SystemExit(f"--model must be {MODEL_HELP}; got {name!r}")
    from geowarlock.custom import load_custom

    base = load_model("dino-frozen", len(CITIES), checkpoint, device)
    model, info = load_custom(path, base.backbone)
    names = {city: entry["name"] for city, entry in info["new_cities"].items()}
    return model, info["classes"], info["name"], names


def main():
    parser = argparse.ArgumentParser(description="Guess which city a street photo is from.")
    parser.add_argument("images", nargs="+", help="image files or folders")
    parser.add_argument("--model", default="dino-frozen", help=MODEL_HELP)
    parser.add_argument("--checkpoint", help="Override the model's default checkpoint path")
    parser.add_argument("--top", type=int, default=3, help="How many guesses to show")
    args = parser.parse_args()

    images, skipped = find_images(args.images)
    missing = [p for p in images if not p.exists()]
    for path in skipped:
        print(f"(skipped {path}: not an image)")
    if missing:
        raise SystemExit(f"Not found: {', '.join(map(str, missing))}")
    if not images:
        raise SystemExit("No images to look at.")

    device = default_device()
    model, classes, _, names = load_for_inference(args.model, args.checkpoint, device)
    for path in images:
        try:
            image = open_image(path)
        except OSError:
            print(f"(skipped {path}: can't read it as an image)")
            continue
        print(path)
        for rank, (city, p) in enumerate(top_k(city_probabilities(model, image, device),
                                               args.top, classes), start=1):
            print(f"  {rank}. {names.get(city) or display_name(city):<15} {p:6.1%}")


if __name__ == "__main__":
    main()

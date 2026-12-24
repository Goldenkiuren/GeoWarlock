"""Build best_models/msls_features.pth, the "feature bank" geowarlock-add-cities trains with.

It holds frozen-DINOv2 features of a sample of the 28 cities' training images, so
a new head can learn extra cities without forgetting the old ones and without the
57 GB dataset. Needs the MSLS training set in data/ (see the README) and is best
run on a GPU:

    uv run python scripts/build_feature_bank.py

The released file was built with the defaults below (120 images per city, 2 of
the 10 views each, seed 0).
"""

import argparse
import random
from pathlib import Path

import torch

from geowarlock.cities import CITIES
from geowarlock.custom import FEATURE_BANK, photo_features
from geowarlock.data import create_splits
from geowarlock.models import load_model
from geowarlock.photos import open_image
from geowarlock.predict import default_device


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--per-city", type=int, default=120)
    parser.add_argument("--views", type=int, default=2, help="views kept per image (of 10)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=FEATURE_BANK)
    args = parser.parse_args()

    train_paths, train_labels, _, _, class_names = create_splits(args.data_dir)
    if class_names != CITIES:
        raise SystemExit(f"Expected the 28 cities in {args.data_dir}, found {class_names}")
    by_city = {i: [] for i in range(len(CITIES))}
    for path, label in zip(train_paths, train_labels):
        by_city[label].append(path)

    device = default_device()
    backbone = load_model("dino-frozen", len(CITIES), device=device).backbone
    rng = random.Random(args.seed)
    features, labels = [], []
    for label, paths in by_city.items():
        chosen = rng.sample(sorted(map(str, paths)), min(args.per_city, len(paths)))
        for path in chosen:
            try:
                views = photo_features(backbone, open_image(path), device)
            except OSError:
                continue  # a few MSLS files are corrupt
            keep = rng.sample(range(len(views)), args.views)
            features.append(views[keep].half())
            labels += [label] * args.views
        print(f"  {CITIES[label]}: {len(chosen)} images")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cities": CITIES, "features": torch.cat(features),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "per_city": args.per_city, "views": args.views, "seed": args.seed},
               args.output)
    size = args.output.stat().st_size / 1e6
    print(f"Saved {len(labels)} features to {args.output} ({size:.1f} MB)")


if __name__ == "__main__":
    main()

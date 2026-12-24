"""Evaluate a model on labeled images: by default the 140 Google Street View
screenshots in test_images/, five per city.

The true city comes from each photo's folder or file name (see
geowarlock.photos.city_from_path):

    test_images/tk2.png          the two-letter codes in geowarlock.cities.CITY_CODES
    my_photos/tokyo/IMG_1.jpg    a folder named after the city
    my_photos/sao_paulo_3.jpg    a file name that starts with the city

Reports top-1 accuracy per city and per continent, and how often the true answer
was 2nd or 3rd instead. Photos without a city in their name are skipped.

    geowarlock-eval --model dino-frozen
    geowarlock-eval --images my_photos/
"""

import argparse
from collections import defaultdict
from pathlib import Path

from geowarlock.cities import CITIES, CONTINENTS, display_name
from geowarlock.photos import city_from_path, find_images, open_image
from geowarlock.predict import (
    MODEL_HELP,
    city_probabilities,
    default_device,
    load_for_inference,
    top_k,
)

RANKS = ("1st", "2nd", "3rd", "miss")


def _rank_of(truth: str, guesses: list[str]) -> str:
    return RANKS[guesses.index(truth)] if truth in guesses else "miss"


def _print_table(title: str, stats: dict):
    print(f"\n{title:<15} | {'total':>5} | {'top-1':>11} | {'2nd':>3} | {'3rd':>3} | {'miss':>4}")
    print("-" * 56)
    for name, s in stats.items():
        total = sum(s.values())
        top1 = f"{s['1st']} ({s['1st'] / total:.0%})"
        print(f"{name:<15} | {total:>5} | {top1:>11} | "
              f"{s['2nd']:>3} | {s['3rd']:>3} | {s['miss']:>4}")


def labeled_images(folder: Path, names: dict[str, str] | None = None):
    """(path, true city) for every image under `folder` whose name says its city."""
    images, _ = find_images([folder])
    labeled = []
    for path in images:
        city = city_from_path(path.relative_to(folder), names)
        if city:
            labeled.append((path, city))
    return labeled, len(images) - len(labeled)


def street_view_accuracy(model, classes, folder: Path, device) -> tuple[int, int]:
    """Top-1 hits on the 28 cities' photos in `folder`, for a quick check."""
    labeled, _ = labeled_images(folder)
    hits = 0
    for path, truth in labeled:
        guess = top_k(city_probabilities(model, open_image(path), device), 1, classes)[0][0]
        hits += guess == truth
    return hits, len(labeled)


def main():
    parser = argparse.ArgumentParser(description="Top-3 accuracy on a folder of labeled images.")
    parser.add_argument("--model", default="dino-frozen", help=MODEL_HELP)
    parser.add_argument("--checkpoint", help="Override the model's default checkpoint path")
    parser.add_argument("--images", type=Path, default=Path("test_images"),
                        help="folder of labeled images (default: test_images)")
    args = parser.parse_args()

    if not args.images.is_dir():
        raise SystemExit(f"{args.images} is not a folder")
    device = default_device()
    model, classes, label, names = load_for_inference(args.model, args.checkpoint, device)
    labeled, unlabeled = labeled_images(args.images, names)
    if not labeled:
        raise SystemExit(f"No images in {args.images}/ have a city in their folder or file "
                         "name (e.g. tokyo/photo.jpg or tokyo_1.jpg).")
    unknown = sorted({c for _, c in labeled if c not in classes})
    if unknown:
        raise SystemExit(f"{label} doesn't know: {', '.join(unknown)}")
    print(f"Evaluating {label} on {device}: {len(labeled)} images with five-crop TTA"
          + (f" ({unlabeled} without a city in their name skipped)" if unlabeled else "")
          + "...\n")

    def name(city):
        return names.get(city) or display_name(city)

    by_city = defaultdict(lambda: dict.fromkeys(RANKS, 0))
    by_continent = defaultdict(lambda: dict.fromkeys(RANKS, 0))
    for path, truth in labeled:
        guesses = [city for city, _ in
                   top_k(city_probabilities(model, open_image(path), device), 3, classes)]
        rank = _rank_of(truth, guesses)
        by_city[name(truth)][rank] += 1
        if rank != "1st":
            print(f"{'~' if rank != 'miss' else 'x'} {path.relative_to(args.images)}: "
                  f"guessed {name(guesses[0])}, true {name(truth)} "
                  f"({'not in top 3' if rank == 'miss' else rank})")
        if truth in CITIES:
            continent = CONTINENTS[truth]
            by_continent[continent][_rank_of(continent, [CONTINENTS.get(g) for g in guesses])] += 1

    _print_table("city", dict(sorted(by_city.items())))
    if by_continent:
        _print_table("continent", dict(sorted(by_continent.items())))
    hits = sum(s["1st"] for s in by_city.values())
    print(f"\nOverall top-1 accuracy: {hits}/{len(labeled)} = {hits / len(labeled):.1%}")


if __name__ == "__main__":
    main()

"""Loading the Mapillary Street-Level Sequences (MSLS) dataset and splitting it
into train and validation sets without leakage.

Expected layout (the MSLS training set, one folder per city):

    data/<city>/{database,query}/images/<key>.jpg
    data/<city>/{database,query}/raw.csv            key -> lat, lon
    data/<city>/{database,query}/seq_info.csv       key -> sequence_key
    data/<city>/{database,query}/postprocessed.csv  key -> night, control_panel

Consecutive frames of the same street look almost identical, so a random split
would leak them into validation. Instead, for each city the GPS coordinates are
clustered with K-Means and one whole cluster becomes validation. Cities without
GPS fall back to a split by capture sequence, then to a random split.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SUBFOLDERS = ("database", "query")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
MIN_IMAGES_PER_CITY = 200
N_CLUSTERS = 5

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.4, 1.0)),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=20),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class CityDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        label = self.labels[idx]
        try:
            image = Image.open(self.image_paths[idx]).convert("RGB")
        except Exception:
            # A handful of MSLS files are corrupt; don't let one kill an epoch.
            return torch.zeros((3, IMG_SIZE, IMG_SIZE)), label
        if self.transform:
            image = self.transform(image)
        return image, label


def _read_column_map(csv_path: Path, value_columns):
    """Map each image key to the given column(s) of a metadata CSV."""
    if not csv_path.exists():
        return {}
    try:
        df = pd.read_csv(csv_path)
        keys = df["key"].astype(str)
        if len(value_columns) == 1:
            return dict(zip(keys, df[value_columns[0]].astype(str)))
        return dict(zip(keys, zip(*(df[c] for c in value_columns))))
    except Exception:
        return {}


def _allowed_keys(meta_path: Path):
    """Keys of daytime, outdoor images (drops night shots and dashboard captures)."""
    if not meta_path.exists():
        return None
    try:
        df = pd.read_csv(meta_path)
        clean = df[(df["night"] == False) & (df["control_panel"] == False)]  # noqa: E712
        return set(clean["key"].astype(str))
    except Exception:
        return None


def _scan_city(city_dir: Path):
    """Collect (paths, gps coords, sequence ids) for every usable image of a city."""
    key_to_gps, key_to_seq = {}, {}
    for sub in SUBFOLDERS:
        key_to_gps.update(_read_column_map(city_dir / sub / "raw.csv", ["lat", "lon"]))
        key_to_seq.update(_read_column_map(city_dir / sub / "seq_info.csv", ["sequence_key"]))

    paths, coords, sequences = [], [], []
    for sub in SUBFOLDERS:
        images_dir = city_dir / sub / "images"
        if not images_dir.exists():
            continue
        allowed = _allowed_keys(city_dir / sub / "postprocessed.csv")
        for fname in os.listdir(images_dir):
            if not fname.lower().endswith(IMAGE_EXTENSIONS):
                continue
            key = os.path.splitext(fname)[0]
            if allowed is not None and key not in allowed:
                continue
            paths.append(str(images_dir / fname))
            coords.append(key_to_gps.get(key, (0.0, 0.0)))
            sequences.append(key_to_seq.get(key, key))
    return paths, coords, sequences


def _split_city(paths, coords, sequences, val_size, spatial):
    """Return (train_paths, val_paths) for one city, and the method used."""
    coords = np.array(coords)
    if spatial and len(np.unique(coords, axis=0)) >= N_CLUSTERS:
        try:
            clusters = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=42).fit_predict(coords)
            train = [p for p, c in zip(paths, clusters) if c != 0]
            val = [p for p, c in zip(paths, clusters) if c == 0]
            return train, val, "spatial (GPS K-Means)"
        except Exception:
            pass

    unique_seqs = sorted(set(sequences))  # sorted so the split is reproducible
    if len(unique_seqs) > 1:
        train_seqs, _ = train_test_split(unique_seqs, test_size=val_size, random_state=42)
        train_seqs = set(train_seqs)
        train = [p for p, s in zip(paths, sequences) if s in train_seqs]
        val = [p for p, s in zip(paths, sequences) if s not in train_seqs]
        return train, val, "by sequence"

    train, val = train_test_split(paths, test_size=val_size, random_state=42)
    return train, val, "random"


def create_splits(root_dir, val_size=0.2, spatial=True):
    """Scan the dataset and build leakage-free train/val splits.

    Returns (train_paths, train_labels, val_paths, val_labels, class_names).
    Cities with fewer than MIN_IMAGES_PER_CITY usable images are dropped.
    """
    root = Path(root_dir)
    candidates = sorted(d.name for d in root.iterdir() if d.is_dir())
    print(f"Scanning {len(candidates)} cities in {root}...")

    city_data = {}
    for city in candidates:
        paths, coords, sequences = _scan_city(root / city)
        if len(paths) < MIN_IMAGES_PER_CITY:
            print(f"  [skipping] {city}: only {len(paths)} images")
            continue
        city_data[city] = (paths, coords, sequences)

    class_names = list(city_data)
    print(f"Keeping {len(class_names)} cities.")

    train_paths, train_labels, val_paths, val_labels = [], [], [], []
    for label, city in enumerate(class_names):
        paths, coords, sequences = city_data[city]
        train, val, method = _split_city(paths, coords, sequences, val_size, spatial)
        print(f"  {city}: {len(paths)} images, {len(set(sequences))} sequences -> {method}")
        train_paths += train
        train_labels += [label] * len(train)
        val_paths += val
        val_labels += [label] * len(val)

    return train_paths, train_labels, val_paths, val_labels, class_names

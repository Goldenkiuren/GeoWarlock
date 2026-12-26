# GeoWarlock

*[Leia em português](README.pt-BR.md)*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ViT%20%2B%20DINOv2-EE4C2C?logo=pytorch&logoColor=white)](#how-it-works)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**GeoWarlock guesses which city a street photo was taken in, and can learn new cities from a folder of photos in seconds.**

![GeoWarlock in use: three models guess an example photo, a heatmap shows where they looked, two new cities are taught from a folder of photos, the new model recognizes a Nairobi street the others miss, and a batch of photos is scored](assets/demo.gif)

<sub>A real session with the released models on a GPU; nothing is simulated. Waits while photos
are read, the new head trains and the batch runs are sped up 3×, the rest 1.25×. Photos: Google
Street View screenshots, and Mapillary (MSLS) images of Amman and Nairobi.</sub>

It compares three Vision Transformers trained on 286k street-level images from 28 cities: a
ViT-B/16 pretrained on ImageNet, and [DINOv2](https://github.com/facebookresearch/dinov2) both
frozen and fine-tuned. A local web viewer runs them side by side, marks their guesses on a
pixel map, shows which parts of the photo each answer relied on, scores whole folders of
photos, and teaches the frozen DINOv2 new cities, in English or Portuguese.

Built for the Deep Learning course at UFRGS (2025). Code by Augusto Mattei Grohmann. Report and
slides ([report](docs/report.pdf), [slides](docs/slides.pdf), in Portuguese) by Augusto Mattei
Grohmann and Angelo Fernandes Oliveira.

## Results

Each model was trained for 5 epochs, then tested two ways: on a validation split of the
training data, and on 140 Google Street View screenshots (5 per city, in
[test_images/](test_images)). The screenshots are the harder test, since they come from a
different source than the training images.

| Model | Validation accuracy | Street View top-1 |
| :--- | :---: | :---: |
| ViT-B/16 (ImageNet, fully fine-tuned) | 83.5% | 45.0% (63/140) |
| **DINOv2 frozen** (only the head is trained) | 92.6% | **73.6%** (103/140) |
| DINOv2 fine-tuned | **94.6%** | 72.9% (102/140) |

- **DINOv2 wins by a lot.** It's about 9 points ahead of the ViT on validation and about 28
  points ahead on the Street View screenshots.
- **Fine-tuning DINOv2 didn't pay off.** It had the best validation score but did slightly
  worse on Street View, and when it was wrong it was more often wrong about the continent too.
  Training only the head was cheaper and generalized better.
- **The frozen DINOv2 got all 60 European screenshots right.** North America was its weakest
  continent (83%).

It also does something sensible with cities it has never seen. Porto Alegre isn't one of the
28, but for this photo of the UFRGS campus the frozen DINOv2 answers São Paulo, the closest
city it knows.

<img src="assets/examples/porto-alegre.jpg" width="420" alt="UFRGS Campus Vale gate in Porto Alegre">

### Teaching new cities

Amman and Nairobi are the two MSLS cities that were dropped from training for having too few
usable images. Teaching them to the frozen DINOv2 from 40 photos each takes about 3 seconds in
the viewer on a GPU (reading the 80 photos, then training), or about a minute on a CPU:

| | Result |
| :--- | :---: |
| Held-back photos guessed right (one in five, never trained on) | 14/16 (Amman 6/8, Nairobi 8/8) |
| The original 28 cities on the Street View screenshots | 73.6% (103/140), unchanged |

The new model keeps the original head as it is and only adds outputs, so it scores exactly what
the frozen DINOv2 did on the 28 cities. With 8 test photos per city, the held-back numbers are a
rough check, not a benchmark.

## How it works

```mermaid
flowchart LR
    A["MSLS street images<br/>28 cities"] --> B["Filter night and<br/>dashboard shots"]
    B --> C["Spatial split<br/>K-Means on GPS"]
    C --> D["Balanced sampling<br/>weight 1/N per city"]
    D --> E["ViT-B/16 or DINOv2<br/>+ MLP head"]
    E --> F["Five-crop<br/>test-time augmentation"]
    F --> G["Top-3 cities"]
```

1. **Data.** The images come from the [Mapillary Street-Level Sequences](https://www.mapillary.com/dataset/places)
   (MSLS) training set. Night images and dashboard captures were filtered out using the
   dataset's metadata. Cities with fewer than 200 remaining images (Amman and Nairobi) were
   dropped, which left 28 cities: 233k images for training and 53k for validation.
2. **No leakage between splits.** Mapillary images come in sequences of consecutive frames
   along the same street. A random split would put near-duplicates on both sides and inflate
   validation accuracy. Instead, each city's GPS coordinates are clustered with K-Means (k=5),
   and one whole cluster becomes the validation set. Cities without GPS data are split by
   sequence instead.
3. **Class balance.** The number of images per city varies widely. A `WeightedRandomSampler`
   with weights 1/N<sub>city</sub> makes every city equally likely in each batch.
4. **Models.** Three backbones share the same head: Linear(512) → ReLU → Dropout(0.5) →
   Linear(28). See the table below.
5. **Inference.** Test-time augmentation: the image is resized to 256 px and cut into five
   224 px crops (four corners and the center). The averaged softmax over the crops is the
   prediction. Phone photos taken in portrait are turned upright first, using their EXIF
   orientation.

### Models

| | ViT-B/16 | DINOv2 frozen | DINOv2 fine-tuned |
| :--- | :---: | :---: | :---: |
| Backbone | ViT-B/16, ImageNet-1k | DINOv2 ViT-B/14 | DINOv2 ViT-B/14 |
| Trained parameters | all | head only | all |
| Learning rate | 1e-4 | 1e-3 | 5e-6 backbone, 1e-4 head |
| Batch size | 128 | 128 | 32 |
| Weight decay | 1e-3 | 1e-3 | 1e-2 |

All three use AdamW, a cosine LR schedule, cross-entropy with 0.1 label smoothing, mixed
precision, and augmentation: random resized crops, color jitter, ±20° rotation and horizontal
flips.

### Teaching new cities

```mermaid
flowchart LR
    A["Your photos<br/>one folder per city"] --> B["Frozen DINOv2<br/>10 views per photo"]
    K["Feature bank<br/>120 images × 28 cities"] --> C
    B --> C["Trained head + one new<br/>output per city"]
    C --> D["Train only the<br/>new outputs"]
    D --> E["Model for 28 + N cities<br/>custom_models/"]
```

The frozen DINOv2's backbone never changes, so a new city only needs new outputs on the head.
Each photo goes through the backbone as 10 views (the five crops, plain and mirrored). A small
"feature bank" of backbone features from the original training images (120 per city) stands in
for the 57 GB dataset, so the new outputs learn to stay quiet on the old cities. Everything else
in the head stays exactly as trained. One photo in five per city is held back to measure the
result, then the final head trains on all of them. A city's location on the map comes from its
photos' GPS tags, a `cities.json` file, or a click on the map.

### Where it looked

The heatmap uses occlusion: each part of the photo is blurred in turn, and the drop in the
model's confidence in its answer is measured with the same five-crop inference. The parts whose
blurring costs the most are lit up, and the caption gives the size of the largest drop. This
tests the model's behavior directly and works the same for every model, taught ones included.
A gradient-based map was tried too, but on DINOv2 it concentrates on a few tokens and is much
noisier.

## Getting started

### Requirements

- **Python 3.10+** and [uv](https://github.com/astral-sh/uv) (or pip).
- **A GPU is optional for inference and for teaching new cities**; training the three models
  needs an NVIDIA GPU with CUDA. On a CPU, the heatmap uses a coarser grid and takes about
  13 seconds per model, and teaching takes about 0.7 seconds per photo.
- **Internet on first run**: the DINOv2 code is fetched from `facebookresearch/dinov2` through
  `torch.hub` the first time a DINOv2 model loads.

### Install

```bash
git clone https://github.com/Goldenkiuren/GeoWarlock.git
cd GeoWarlock
uv sync            # or: pip install -e .
```

The three trained checkpoints (~350 MB each) and the feature bank for teaching new cities
(10 MB) are attached to the [v1.0.0 release](https://github.com/Goldenkiuren/GeoWarlock/releases/tag/v1.0.0).
Download them into `best_models/`:

```bash
mkdir -p best_models && cd best_models
for f in frozen_dinov2_best.pth dinov2_best.pth vit16_best.pth msls_features.pth; do
  curl -LO https://github.com/Goldenkiuren/GeoWarlock/releases/download/v1.0.0/$f
done
cd ..
```

### Web viewer

```bash
uv run geowarlock-web
```

It loads the models and opens `http://127.0.0.1:7861`. The server only listens on this computer.
The viewer has three tabs:

- **Guess a photo.** Drop, paste or pick a photo, or click an example. All models answer side
  by side, with their first guesses marked on the map. For your own photos, the "Actual city"
  picker marks where it was really taken (one of the known cities, or any place by clicking the
  map), which adds right, 2nd/3rd guess or missed badges. "Where it looked" shows the heatmap
  for the model picked next to it.
- **Test a batch.** Drop photos or a whole folder. Photos named after their city are scored:
  a folder named after the city (`tokyo/IMG_1.jpg`), a file name that starts with it
  (`sao_paulo_2.jpg`), or the test-image codes (`tk2.png`). Each model gets a score, and any
  photo opens in the first tab.
- **Teach a city.** Drop a folder with one subfolder of photos per new city, five or more each:

  ```
  my_cities/
    amman/      photo1.jpg, photo2.jpg, ...
    nairobi/    ...
  ```

  Place any city without GPS tags on the map, name the model and press "Teach it". The new
  model appears as an extra card in every tab, is saved in `custom_models/`, and loads again
  the next time the viewer starts. "Your models" lists them with a button to remove each one.

The EN | PT switch in the title bar changes the whole page between English and Portuguese.
In the URL, `?lang=pt` picks Portuguese and `?example=tokyo.jpg` runs an example right away.

### Command line

```bash
uv run geowarlock-predict my_photos/                    # top-3 guesses for files or folders
uv run geowarlock-eval                                  # reproduce the Street View numbers
uv run geowarlock-eval --images my_photos/              # score your own photos, named by city
uv run geowarlock-add-cities my_cities/                 # teach new cities (same folder layout)
uv run geowarlock-predict photo.jpg --model custom_models/my-cities.pth
```

`--model` takes `vit`, `dino-frozen` (default), `dino-tuned`, or a model file made by
`geowarlock-add-cities`. `geowarlock-add-cities` also re-checks the 28 cities on
`test_images/`. A `cities.json` in the folder can set names and locations:
`{"porto-alegre": {"name": "Porto Alegre", "lat": -30.03, "lon": -51.23}}`.

### Train and test

Download the MSLS training set into `data/` (one folder per city, ~57 GB), then:

```bash
uv run geowarlock-train --model dino-frozen             # checkpoints go to checkpoints/
uv run python scripts/build_feature_bank.py             # rebuild best_models/msls_features.pth
```

The tests need no model weights and take a few seconds:

```bash
uv run pytest
```

## Project layout

```
src/geowarlock/
  cities.py     the 28 classes, test-image codes, continents
  data.py       MSLS loading, filtering and the leakage-free spatial split
  models.py     the three classifiers and their training hyperparameters
  train.py      training loop (geowarlock-train)
  predict.py    five-crop TTA inference (geowarlock-predict)
  evaluate.py   per-city and per-continent accuracy (geowarlock-eval)
  photos.py     upright loading, photo GPS, the city in a photo's name
  explain.py    occlusion heatmaps ("Where it looked")
  custom.py     teaching new cities (geowarlock-add-cities)
  web/          browser viewer: local server + pixel page (geowarlock-web)
tests/          pytest suite (no model weights needed)
assets/         demo GIF, screenshot and example photos
scripts/        build_land_map.py (the viewer's pixel world map), build_feature_bank.py
test_images/    140 Street View screenshots, named <city code><n>.png
docs/           report and slides (Portuguese)
```

## Limitations

- **28 cities out of the box.** Any other place gets the closest-looking city the model knows,
  as with Porto Alegre → São Paulo above, until it's taught as a new city.
- **Daytime street-level photos.** Night images and dashboard captures were filtered out of
  training, so photos like those are outside what the models have seen.
- **Uneven by region.** Even the best model is weakest on North America (83% on the Street
  View screenshots, against 100% for Europe).
- **New cities: only for the frozen DINOv2, and only as good as the photos.** A handful of
  photos per city gives a rough model, and the held-back check is optimistic when the photos
  come from a few long sequences of the same streets.
- **A coarse heatmap.** It's a 12 × 7 grid on a GPU (8 × 5 on a CPU), and shows which parts of
  the photo the answer depends on, not why.
- **No text reading.** Many street photos contain signs, shop names or license plates.
  Combining OCR (for example EasyOCR or PaddleOCR) with the image features would probably help
  most where the image models struggle, especially the ViT.

## License

The GeoWarlock source code is released under the [MIT License](LICENSE). The models and data
it builds on have their own terms:

| Model / data | License |
|---|---|
| [DINOv2](https://github.com/facebookresearch/dinov2) code and weights (via `torch.hub`) | Apache 2.0 |
| ViT-B/16 ImageNet-1k weights (via [torchvision](https://github.com/pytorch/vision)) | torchvision is BSD 3-Clause; ImageNet's terms may apply to the weights |
| [Mapillary Street-Level Sequences](https://www.mapillary.com/dataset/places) (training data for the released checkpoints and the feature bank; the Amman and Nairobi photos in the demo) | see Mapillary's terms (research and commercial editions) |
| Google Street View screenshots in `test_images/` and `assets/examples/` | Google imagery, included only to evaluate and demonstrate the models; Google's terms apply |
| [Natural Earth](https://www.naturalearthdata.com/) 1:50m land, rasterized into the viewer's map | public domain |

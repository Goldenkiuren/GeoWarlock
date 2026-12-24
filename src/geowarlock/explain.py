"""Where a model looked: occlusion sensitivity.

Each part of the photo is blurred in turn, and the model's confidence in its
answer is measured again with the same five-crop inference it normally uses.
Parts whose blurring costs the most confidence are the ones the answer relied on.
Unlike attention maps, this tests the model's behavior directly, for any model.
"""

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision.transforms import functional as TF

from geowarlock.data import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

# Finer on a GPU; on a CPU the coarse grid keeps it to a few seconds per model.
GRIDS = {"cuda": (12, 7), "cpu": (8, 5)}
BATCH = 110


def _views(tensor: torch.Tensor) -> torch.Tensor:
    return torch.stack(TF.five_crop(tensor, IMG_SIZE))


@torch.no_grad()
def occlusion_map(model, image: Image.Image, class_index: int, device) -> dict:
    """How much blurring each cell lowers the probability of `class_index`.

    Returns {"cols", "rows", "grid": rows x cols values in 0..1 (1 = the cell that
    matters most), "drop": the largest confidence drop, in probability points}.
    Windows of 2x2 cells slide one cell at a time; each cell gets the average drop
    of the windows that covered it.
    """
    cols, rows = GRIDS.get(torch.device(device).type, GRIDS["cpu"])
    small = TF.resize(image.convert("RGB"), 256)
    sharp = TF.normalize(TF.to_tensor(small), IMAGENET_MEAN, IMAGENET_STD)
    blurred = TF.normalize(TF.to_tensor(small.filter(ImageFilter.GaussianBlur(12))),
                           IMAGENET_MEAN, IMAGENET_STD)
    height, width = sharp.shape[1:]

    windows, batches = [], []
    for r in range(rows - 1):
        for c in range(cols - 1):
            y0, y1 = r * height // rows, (r + 2) * height // rows
            x0, x1 = c * width // cols, (c + 2) * width // cols
            occluded = sharp.clone()
            occluded[:, y0:y1, x0:x1] = blurred[:, y0:y1, x0:x1]
            windows.append((r, c))
            batches.append(_views(occluded))
    crops = torch.cat([_views(sharp), *batches])  # the unoccluded photo goes first

    probs = []
    use_amp = torch.device(device).type == "cuda"
    for i in range(0, len(crops), BATCH):
        with torch.autocast("cuda", enabled=use_amp):
            logits = model(crops[i:i + BATCH].to(device))
        probs.append(logits.float().softmax(1)[:, class_index].cpu())
    p = torch.cat(probs).reshape(-1, 5).mean(1).numpy()
    base, occluded_p = p[0], p[1:]

    drop, count = np.zeros((rows, cols)), np.zeros((rows, cols))
    for (r, c), value in zip(windows, base - occluded_p):
        drop[r:r + 2, c:c + 2] += value
        count[r:r + 2, c:c + 2] += 1
    drop = np.clip(drop / count, 0, None)
    peak = float(drop.max())
    grid = drop / peak if peak > 0 else drop
    return {"cols": cols, "rows": rows, "grid": np.round(grid, 3).tolist(),
            "drop": round(peak, 4)}

"""Reading photos the way people actually have them.

- Phone photos taken in portrait are stored sideways with an EXIF "Orientation" tag;
  open_image() applies it, so the models see the photo upright.
- photo_gps() reads where a photo was taken, when the camera saved it.
- city_from_path() works out which city a photo shows from its folder or file name
  ("tokyo/IMG_1.jpg", "sao_paulo_2.jpg", or the test_images codes like "tk2.png").
"""

import io
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path, PurePath

from PIL import Image, ImageOps

from geowarlock.cities import CITIES, CITY_CODES, display_name

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

# Other names people use for the 28 cities, including the viewer's Portuguese names.
_ALIASES = {
    "amsterdam": ["amsterda"], "athens": ["atenas", "athina"], "bengaluru": ["bangalore"],
    "berlin": ["berlim"], "budapest": ["budapeste"], "cph": ["copenhagen", "copenhague",
    "kobenhavn"], "helsinki": ["helsinque"], "london": ["londres"], "moscow": ["moscou",
    "moskva"], "sf": ["sanfrancisco", "saofrancisco"], "stockholm": ["estocolmo"],
    "tokyo": ["toquio"], "zurich": ["zurique"],
}


def open_image(source: str | Path | bytes) -> Image.Image:
    """Open an image file (or its bytes) upright and in RGB."""
    image = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
    gps = photo_gps(image)
    upright = ImageOps.exif_transpose(image).convert("RGB")
    upright.info["gps"] = gps  # transposing drops the EXIF block, so keep what we need
    return upright


def _degrees(value) -> float:
    d, m, s = (float(x) for x in value)
    return d + m / 60 + s / 3600


def photo_gps(image: Image.Image) -> tuple[float, float] | None:
    """(lat, lon) from the photo's EXIF GPS tags, or None if it has none."""
    if "gps" in image.info:
        return image.info["gps"]
    try:
        gps = image.getexif().get_ifd(0x8825)  # the GPSInfo block
        lat, lon = _degrees(gps[2]), _degrees(gps[4])
    except (KeyError, TypeError, ValueError, ZeroDivisionError, AttributeError):
        return None
    if gps.get(1) == "S":
        lat = -lat
    if gps.get(3) == "W":
        lon = -lon
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        return None
    return round(lat, 5), round(lon, 5)


def find_images(paths: Iterable[str | Path]) -> tuple[list[Path], list[Path]]:
    """Expand files and folders (recursively) into image files, sorted.

    Returns (images, skipped): skipped are files that aren't images by extension.
    """
    images, skipped = [], []
    for path in map(Path, paths):
        files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        for file in files:
            if file.name.startswith("."):
                continue
            (images if file.suffix.lower() in IMAGE_EXTENSIONS else skipped).append(file)
    return images, skipped


def normalize(text: str) -> str:
    """Lowercase ASCII letters only: "São Paulo" -> "saopaulo"."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", ascii_text.lower())


def city_names(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Every accepted spelling (normalized) -> city id. `extra` maps new city ids to names."""
    names = {}
    for city in CITIES:
        names[normalize(city)] = city
        names[normalize(display_name(city))] = city
        for alias in _ALIASES.get(city, []):
            names[alias] = city
    for city, name in (extra or {}).items():
        names[normalize(city)] = city
        names[normalize(name)] = city
    return names


def city_from_path(path: str | PurePath, extra: dict[str, str] | None = None) -> str | None:
    """Which city a photo is labeled with by its name, or None.

    Folders win over the file name, the closest folder first: in
    "trip/tokyo/IMG_1.jpg" the photo is Tokyo. A file name counts when it starts
    with a city ("sao-paulo_2.jpg") or is a test_images code ("tk2.png").
    """
    names = city_names(extra)
    parts = PurePath(str(path).replace("\\", "/")).parts
    for folder in reversed(parts[:-1]):
        if normalize(folder) in names:
            return names[normalize(folder)]
    stem = PurePath(parts[-1]).stem.lower() if parts else ""
    code = re.fullmatch(r"([a-z]{2})\d+", stem)
    if code and code.group(1) in CITY_CODES:
        return CITY_CODES[code.group(1)]
    words = [w for w in re.split(r"[^a-z]+", normalize_keep_separators(stem)) if w]
    # Longest run of leading words that names a city: "sao_paulo_2" -> "saopaulo".
    for end in range(len(words), 0, -1):
        joined = "".join(words[:end])
        if joined in names:
            return names[joined]
    return None


def normalize_keep_separators(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return ascii_text.lower()


def slug(text: str) -> str:
    """A file- and id-safe name: "Porto Alegre!" -> "porto-alegre"."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")

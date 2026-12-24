"""Reading photos: orientation, GPS, and the city in a photo's name."""

from pathlib import Path

import pytest
from PIL import Image

from geowarlock.photos import city_from_path, find_images, open_image, photo_gps, slug


def _jpeg(path: Path, size=(40, 20), exif=None) -> Path:
    image = Image.new("RGB", size, "white")
    image.paste((255, 0, 0), (0, 0, 10, 20))  # a red stripe on the left
    image.save(path, exif=exif if exif is not None else Image.Exif())
    return path


def test_portrait_phone_photo_is_turned_upright(tmp_path):
    # Phones store portrait photos sideways plus Orientation=6 ("rotate 90° to view").
    exif = Image.Exif()
    exif[0x0112] = 6
    image = open_image(_jpeg(tmp_path / "phone.jpg", (40, 20), exif))
    assert image.size == (20, 40)
    assert image.mode == "RGB"


def test_gps_is_read_from_exif(tmp_path):
    exif = Image.Exif()
    gps = exif.get_ifd(0x8825)
    gps.update({1: "S", 2: (30.0, 1.0, 48.0), 3: "W", 4: (51.0, 13.0, 48.0)})
    image = open_image(_jpeg(tmp_path / "gps.jpg", exif=exif))
    lat, lon = image.info["gps"]
    assert lat == pytest.approx(-30.03, abs=1e-3)
    assert lon == pytest.approx(-51.23, abs=1e-3)


def test_photo_without_gps(tmp_path):
    assert photo_gps(Image.open(_jpeg(tmp_path / "plain.jpg"))) is None


def test_open_image_reads_bytes(tmp_path):
    raw = _jpeg(tmp_path / "x.jpg").read_bytes()
    assert open_image(raw).size == (40, 20)


@pytest.mark.parametrize("path, city", [
    ("test_images/tk2.png", "tokyo"),            # test_images codes
    ("sp5.png", "saopaulo"),
    ("trip/tokyo/IMG_1.jpg", "tokyo"),           # a folder named after the city
    ("Copenhagen/DSC01.jpg", "cph"),
    ("londres/foto.jpg", "london"),              # Portuguese names work too
    ("sao_paulo_2.jpg", "saopaulo"),             # a file name starting with the city
    ("São Paulo 3.jpeg", "saopaulo"),
    ("san-francisco.png", "sf"),
    ("tokyo/paris_trip.jpg", "tokyo"),           # the folder wins over the file name
    ("IMG_0042.jpg", None),
    ("parisian_cafe.jpg", None),
    ("zz9.png", None),
    ("rome/IMG_1.jpg", None),
])
def test_city_from_path(path, city):
    assert city_from_path(path) == city


def test_city_from_path_knows_new_cities():
    new = {"porto-alegre": "Porto Alegre"}
    assert city_from_path("my_cities/porto-alegre/1.jpg", new) == "porto-alegre"
    assert city_from_path("porto_alegre_1.jpg", new) == "porto-alegre"


def test_find_images_walks_folders_and_skips_other_files(tmp_path):
    (tmp_path / "a").mkdir()
    _jpeg(tmp_path / "a" / "1.jpg")
    _jpeg(tmp_path / "2.png")
    (tmp_path / "notes.txt").write_text("hi")
    (tmp_path / ".hidden.jpg").write_text("")
    images, skipped = find_images([tmp_path])
    assert sorted(p.name for p in images) == ["1.jpg", "2.png"]
    assert [p.name for p in skipped] == ["notes.txt"]


def test_slug():
    assert slug("Porto Alegre!") == "porto-alegre"
    assert slug("São Paulo") == "sao-paulo"

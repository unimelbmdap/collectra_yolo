"""The multichannel YOLO loader reads pixels as they are displayed."""

from pathlib import Path

import pytest
from PIL import Image as PilImage

RED, BLUE = (255, 0, 0), (0, 0, 255)


def make_image(path: Path, orientation: int | None, fmt: str = "PNG") -> Path:
    """A 100x50 image: left half red, right half blue, tagged with ``orientation``.

    Orientation 6 means "rotate 90 degrees clockwise to display", so it shows as
    50x100 with the red half on top and the blue half at the bottom.
    """
    pixels = PilImage.new("RGB", (100, 50), RED)
    pixels.paste(BLUE, (50, 0, 100, 50))
    exif = pixels.getexif()
    if orientation is not None:
        exif[0x0112] = orientation
    pixels.save(path, format=fmt, exif=exif)
    return path


@pytest.fixture
def rotated(tmp_path):
    return make_image(tmp_path / "rotated.png", orientation=6)


def test_multichannel_loader_reads_displayed_pixels(rotated):
    from collectra_yolo.tasks.multichannel import load_channels

    channels = load_channels(rotated)
    assert tuple(channels.shape[1:]) == (100, 50)

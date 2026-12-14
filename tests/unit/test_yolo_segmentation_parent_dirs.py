"""YOLO segmentation training writes into directories that may not exist yet."""

import importlib
import re
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image as PILImage

from collectra import Image, ImageSegmentation
from collectra.tasks.image_segmentation.data import SegmentationSample, export_dataset

from collectra_yolo.tasks import image_segmentation as yolo
from collectra_yolo.tasks.image_segmentation import ImageSegmenterYOLO


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "page.png"
    PILImage.new("RGB", (12, 8), "white").save(path)
    image = Image(name="page", id="page", data=path)
    pixels = np.zeros((8, 12), dtype="uint8")
    pixels[1:6, 2:10] = 1
    mask = tmp_path / "mask.png"
    PILImage.fromarray(pixels).save(mask)
    instance = ImageSegmentation(
        name="text_region", data=path, mask=mask, parents=[image.id]
    )
    return SegmentationSample(image, [instance])


@pytest.fixture
def missing(tmp_path):
    return tmp_path / "missing" / "nested"


def pipeline(path):
    return SimpleNamespace(
        name="mypipeline", path=path, data={"segment": {}}, save=Mock()
    )


def test_yolo_training_copies_its_checkpoint_into_a_missing_pipeline_folder(
    sample, tmp_path, missing, monkeypatch
):
    task = ImageSegmenterYOLO("segment", output="text_region", device="cpu")
    task.pipeline = pipeline(missing)
    output = tmp_path / "output"
    export_dataset([sample], output / "dataset", prompts={"text_region": "text"})

    def run(command, **kwargs):
        (output / "weights").mkdir()
        (output / "weights/best.pt").write_bytes(b"best weights")

    monkeypatch.setattr(yolo.subprocess, "run", run)
    destination = task.train([], output=output, reuse_data=True)
    assert destination.parent == missing
    assert destination.read_bytes() == b"best weights"


def test_yolo_trainer_is_launched_from_this_package(
    sample, tmp_path, missing, monkeypatch
):
    task = ImageSegmenterYOLO("segment", output="text_region", device="cpu")
    task.pipeline = pipeline(missing)
    output = tmp_path / "output"
    export_dataset([sample], output / "dataset", prompts={"text_region": "text"})
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        (output / "weights").mkdir()
        (output / "weights/best.pt").write_bytes(b"best weights")

    monkeypatch.setattr(yolo.subprocess, "run", run)
    task.train([], output=output, reuse_data=True)

    module = re.search(r"from (\S+) import launch", commands[0][3]).group(1)
    assert module.startswith("collectra_yolo.")
    assert callable(importlib.import_module(module).launch)

"""The YOLO task names load the classes in this package."""

import pytest

from collectra.registry import load_task

NAMES = [
    "collectra.ImageClassifierYOLO",
    "collectra.ImageSegmenterYOLO",
    "collectra.ImageSegmentationYOLO",
    "collectra.ObjectDetectorYOLO",
    "collectra.ObjectDetectionYOLO",
]


@pytest.mark.parametrize("name", NAMES)
def test_task_name_loads_class_from_this_package(name):
    assert load_task(name).__module__.startswith("collectra_yolo.")

"""The YOLO task names load the classes in this package."""

from importlib.metadata import entry_points

import pytest

from collectra.registry import load_task

NAMES = [
    "collectra.ImageClassifierYOLO",
    "collectra.ImageSegmenterYOLO",
    "collectra.ImageSegmentationYOLO",
    "collectra.ObjectDetectorYOLO",
    "collectra.ObjectDetectionYOLO",
]


def other_claims(name):
    return [
        entry.value
        for entry in entry_points(group="collectra.tasks", name=name)
        if not entry.value.startswith("collectra_yolo.")
    ]


@pytest.mark.parametrize("name", NAMES)
def test_task_name_loads_class_from_this_package(name):
    # Which one wins is down to discovery order until Collectra drops its copy.
    if other_claims(name):
        pytest.skip("Collectra still registers this name")
    assert load_task(name).__module__.startswith("collectra_yolo.")

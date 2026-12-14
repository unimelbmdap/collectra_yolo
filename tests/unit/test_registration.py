"""The YOLO task names load the classes in this package."""

from importlib.metadata import entry_points

import pytest

from collectra.registry import TASK_GROUP
from collectra_yolo.tasks.image_classifier import ImageClassifierYOLO
from collectra_yolo.tasks.image_segmentation import ImageSegmenterYOLO
from collectra_yolo.tasks.object_detection import ObjectDetectorYOLO

TASKS = {
    "collectra.ImageClassifierYOLO": ImageClassifierYOLO,
    "collectra.ImageSegmenterYOLO": ImageSegmenterYOLO,
    "collectra.ImageSegmentationYOLO": ImageSegmenterYOLO,
    "collectra.ObjectDetectorYOLO": ObjectDetectorYOLO,
    "collectra.ObjectDetectionYOLO": ObjectDetectorYOLO,
}


def ours():
    return {
        entry.name: entry
        for entry in entry_points(group=TASK_GROUP)
        if entry.value.startswith("collectra_yolo.")
    }


def test_registers_the_yolo_names():
    assert ours().keys() == TASKS.keys()


@pytest.mark.parametrize("name", TASKS)
def test_name_points_at_its_class(name):
    assert ours()[name].load() is TASKS[name]


# Remove this once collectra no longer ships its own YOLO tasks.
@pytest.mark.xfail(strict=True, reason="collectra still ships its own yolo tasks")
def test_no_other_package_claims_these_names():
    others = [
        entry.name
        for entry in entry_points(group=TASK_GROUP)
        if entry.name in TASKS and not entry.value.startswith("collectra_yolo.")
    ]
    assert others == []

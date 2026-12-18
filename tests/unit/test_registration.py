"""The YOLO tasks are known by their collectra_yolo names, and by the names they had in Collectra."""

import subprocess
import sys
from importlib.metadata import entry_points

import pytest

import collectra_yolo
from collectra import registry
from collectra.utils import load_class_from_string
from collectra_yolo.tasks.base import YOLOTask
from collectra_yolo.tasks.image_classifier import ImageClassifierYOLO
from collectra_yolo.tasks.image_segmentation import ImageSegmenterYOLO
from collectra_yolo.tasks.object_detection import ObjectDetectorYOLO

TASKS = {
    "collectra_yolo.ImageClassifierYOLO": ImageClassifierYOLO,
    "collectra_yolo.ImageSegmenterYOLO": ImageSegmenterYOLO,
    "collectra_yolo.ObjectDetectorYOLO": ObjectDetectorYOLO,
}

FORMER_NAMES = {
    "collectra.ObjectDetectorYOLO": ObjectDetectorYOLO,
    "collectra.ObjectDetectionYOLO": ObjectDetectorYOLO,
    "collectra.ImageClassifierYOLO": ImageClassifierYOLO,
    "collectra.ImageSegmenterYOLO": ImageSegmenterYOLO,
    "collectra.ImageSegmentationYOLO": ImageSegmenterYOLO,
}


def ours():
    return {
        entry.name: entry
        for entry in entry_points(group=registry.TASK_GROUP)
        if entry.value.startswith("collectra_yolo.")
    }


def test_registers_the_yolo_names():
    assert ours().keys() == TASKS.keys()


@pytest.mark.parametrize("name", TASKS)
def test_name_points_at_its_class(name):
    assert ours()[name].load() is TASKS[name]


@pytest.mark.parametrize("name", TASKS)
def test_a_pipeline_file_can_name_the_task(name):
    assert load_class_from_string(name) is TASKS[name]


def test_the_package_exports_its_tasks():
    assert collectra_yolo.YOLOTask is YOLOTask
    assert {"ObjectDetectorYOLO", "ImageClassifierYOLO", "ImageSegmenterYOLO"} <= set(
        dir(collectra_yolo)
    )


def test_an_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError, match="NoSuchTask"):
        collectra_yolo.NoSuchTask


def test_importing_the_package_does_not_import_ultralytics():
    script = "import sys, collectra_yolo; assert 'ultralytics' not in sys.modules"
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.skipif(
    not hasattr(registry, "MOVED_TASKS"),
    reason="this Collectra does not know the YOLO tasks moved",
)
@pytest.mark.parametrize("name", FORMER_NAMES)
def test_a_name_the_task_had_in_collectra_still_loads_it(name):
    assert load_class_from_string(name) is FORMER_NAMES[name]


@pytest.mark.parametrize(
    "task", sorted(set(TASKS.values()), key=lambda cls: cls.__name__)
)
def test_the_task_card_says_to_install_collectra_yolo(task):
    assert task.requires[0].label == "install collectra_yolo"
    assert "yolo]" not in task.requires[0].label


@pytest.mark.parametrize("name", TASKS)
def test_the_example_pipeline_names_the_task_by_its_new_name(name):
    assert f"type: {name}" in TASKS[name].example

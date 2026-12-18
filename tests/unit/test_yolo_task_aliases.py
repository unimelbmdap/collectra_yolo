"""The YOLO tasks keep their former names as aliases."""

import importlib

import pytest
import yaml

RENAMED = [
    ("ImageSegmentationYOLO", "ImageSegmenterYOLO", "image_segmentation"),
    ("ObjectDetectionYOLO", "ObjectDetectorYOLO", "object_detection"),
]


@pytest.mark.parametrize("old, new, module", RENAMED)
def test_the_old_name_is_the_same_class_as_the_new_one(old, new, module):
    source = importlib.import_module(f"collectra_yolo.tasks.{module}")
    cls = getattr(source, new)
    assert cls.__name__ == new
    assert getattr(source, old) is cls


# A Collectra that still ships its own YOLO tasks loads those for collectra.<name>.
# One that knows the tasks moved (it has registry.MOVED_TASKS) loads these.
@pytest.mark.xfail(
    not hasattr(importlib.import_module("collectra.registry"), "MOVED_TASKS"),
    strict=True,
    raises=AssertionError,
    reason="collectra.<name> still loads collectra's own yolo tasks",
)
@pytest.mark.parametrize("old, new, module", RENAMED)
def test_a_pipeline_file_can_use_either_name(tmp_path, old, new, module):
    from collectra import Pipeline

    cls = getattr(importlib.import_module(f"collectra_yolo.tasks.{module}"), new)
    for index, kind in enumerate([old, new]):
        path = tmp_path / f"pipeline{index}.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "collectra_pipeline_metadata": {
                        "name": "Segments",
                        "ext": "seg",
                        "version": "1",
                    },
                    "segment": {
                        "type": f"collectra.{kind}",
                        "input": "page",
                        "output": "region",
                    },
                }
            )
        )
        task = Pipeline.from_file(path).cli_tasks()["segment"]
        assert type(task) is cls

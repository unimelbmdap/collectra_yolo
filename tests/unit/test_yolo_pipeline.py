"""YOLO tasks in a pipeline file: loading, the GUI graph and training."""

import shutil
from pathlib import Path
from types import SimpleNamespace

from collectra import Pipeline

# Collectra loads a pipeline's task types by import path, and still has its own
# ObjectDetectorYOLO, so name this package's class in full.
YOLO_TYPE = "collectra_yolo.tasks.object_detection.ObjectDetectorYOLO"


def build_pipeline(pipeline: dict) -> Pipeline:
    metadata: dict = pipeline.pop("collectra_pipeline_metadata")
    name = metadata["name"]
    ext = metadata["ext"]
    version = metadata["version"]
    path = pipeline.pop("pipeline_path", "")
    return Pipeline(name, ext, version, path=path, **pipeline)


def test_train(pipeline, tmp_path, monkeypatch):
    from collectra.utils import change_dir

    task_name = "object_detector"
    pipeline[task_name]["type"] = YOLO_TYPE
    pipeline = build_pipeline(pipeline)
    # One Collectra folder is sufficient to exercise pipeline loading and the
    # training lifecycle; the backend boundary is faked below.
    subset = tmp_path / "inputs"
    subset.mkdir()
    shutil.copytree(Path.cwd() / "tests/data/images/bar1.arb", subset / "bar1.arb")
    input_data = [subset]
    training_output = tmp_path / "chosen-training-output"
    with change_dir(tmp_path):
        pipeline.connect()
        task = pipeline.cli_tasks()[task_name]
        assert type(task).__module__ == "collectra_yolo.tasks.object_detection"

        def fake_train(*images, **kwargs):
            assert images
            save_dir = kwargs["base_folder"] / kwargs["log"]
            weights = save_dir / "weights"
            weights.mkdir(parents=True)
            (weights / "best.pt").touch()
            return SimpleNamespace(save_dir=save_dir, results_dict={"mock": True})

        monkeypatch.setattr(task, "_train", fake_train)
        monkeypatch.setattr(
            "collectra_yolo.tasks.object_detection.prepare_object_detection_inputs",
            lambda processed_inputs, *args: processed_inputs,
        )
        monkeypatch.setattr(
            "collectra.tasks.machine_learning.training.save_training_result",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(pipeline, "save", lambda *args, **kwargs: None)
        result = task.train(
            input_data,
            validation="true",
            output=training_output,
        )

    assert result.results_dict == {"mock": True}
    assert result.save_dir == training_output


def test_unannotated_detector_output_has_crop_type(tmp_path):
    pipeline_file = tmp_path / "pipeline.yaml"
    pipeline_file.write_text(
        "collectra_pipeline_metadata: {name: test, ext: sandglass, version: '1.0'}\n"
        "detector:\n"
        f"  type: {YOLO_TYPE}\n"
        "  input: image\n"
        "  output: sandglass\n"
    )
    graph = Pipeline.from_file(pipeline_file).gui_graph()
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert nodes["sandglass"]["detail"] == "collectra.ImageCrop"
    assert nodes["image"]["detail"] == "collectra.Image"

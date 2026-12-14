"""The YOLO tasks on the command line, and what they import."""

import subprocess
import sys

import cappa
import pytest

from collectra.cli import command, group, invoke


class RuntimeApplication:
    def __init__(self, tasks: dict[str, object], calls: list | None = None):
        self.tasks = tasks
        self.calls = calls if calls is not None else []

    @command
    def run(self, inputs: list[str]):
        """Run the complete pipeline."""
        self.calls.append(("run", inputs))

    @command
    def install(self, name: str):
        """Install this pipeline."""

    @group
    def task(self):
        """Operate on a task."""
        return self.tasks


def help_for(app, argv, capsys) -> str:
    with pytest.raises(cappa.HelpExit):
        invoke(app, argv, name="collectra")
    return capsys.readouterr().out


def test_model_task_class_discovery_does_not_import_backends():
    script = (
        "import sys; "
        "from collectra_yolo.tasks.object_detection import ObjectDetectorYOLO; "
        "from collectra_yolo.tasks.image_classifier import ImageClassifierYOLO; "
        "print(*(name in sys.modules for name in "
        "('torch', 'torchvision', 'ultralytics', 'rfdetr', 'transformers')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "False False False False False"
    assert result.stderr == ""


def test_pipeline_help_with_model_tasks_does_not_import_backends(tmp_path):
    pipeline_file = tmp_path / "pipeline.yaml"
    pipeline_file.write_text(
        "Lazy:\n"
        "  type: collectra.Pipeline\n"
        "  ext: collectra\n"
        "  version: 1.0.0\n"
        "detector:\n"
        "  type: collectra_yolo.tasks.object_detection.ObjectDetectorYOLO\n"
        "  model: model.pt\n"
        "rfdetr_detector:\n"
        "  type: collectra.ObjectDetectorRFDETR\n"
        "  model: model.pth\n"
    )
    script = (
        "import sys; import cappa; from collectra.main import main; "
        f"path = {str(pipeline_file)!r}; "
        "\ntry: main(['--pipeline', path, '--help'])"
        "\nexcept cappa.HelpExit: pass"
        "\nprint('BACKENDS', *(name in sys.modules for name in "
        "('torch', 'torchvision', 'ultralytics', 'rfdetr', 'transformers')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "BACKENDS False False False False False" in result.stdout
    assert result.stderr == ""


def test_model_task_classes_have_domain_specific_module_paths():
    from collectra_yolo.tasks.image_classifier import ImageClassifierYOLO
    from collectra_yolo.tasks.object_detection import ObjectDetectorYOLO

    assert ObjectDetectorYOLO.__module__ == "collectra_yolo.tasks.object_detection"
    assert ImageClassifierYOLO.__module__ == "collectra_yolo.tasks.image_classifier"


def test_yolo_task_types_are_siblings():
    from collectra_yolo.tasks.base import YOLOTask
    from collectra_yolo.tasks.image_classifier import ImageClassifierYOLO
    from collectra_yolo.tasks.object_detection import ObjectDetectorYOLO

    assert issubclass(ObjectDetectorYOLO, YOLOTask)
    assert issubclass(ImageClassifierYOLO, YOLOTask)
    assert not issubclass(ImageClassifierYOLO, ObjectDetectorYOLO)


def test_concrete_model_tasks_own_typed_train_commands(capsys):
    from collectra import ObjectDetectorDETR
    from collectra_yolo.tasks.image_classifier import ImageClassifierYOLO

    app = RuntimeApplication(
        {
            "classifier": ImageClassifierYOLO("classifier", model="model.pt"),
            "detector": ObjectDetectorDETR("detector", model="default"),
        }
    )
    classifier_help = help_for(app, ["task", "classifier", "train", "--help"], capsys)
    detector_help = help_for(app, ["task", "detector", "train", "--help"], capsys)

    assert "--imgsz" in classifier_help
    assert "--model" in classifier_help
    assert "--output" in classifier_help
    assert "--min-size" in classifier_help
    assert "--learning-rate" in classifier_help
    assert "--model-name" not in classifier_help
    assert "--model-name" in detector_help
    assert "--output" in detector_help
    assert "--weight-decay" in detector_help

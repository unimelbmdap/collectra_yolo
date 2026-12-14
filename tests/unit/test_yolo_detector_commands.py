"""The YOLO detector has the commands every object detector shares."""

import pytest

from collectra.cli import CLI_KIND, invoke
from collectra.tasks.object_detection.base import ObjectDetector

from collectra_yolo.tasks.object_detection import ObjectDetectorYOLO


def test_detector_run_commands_accept_force(capsys):
    with pytest.raises(SystemExit):
        invoke(ObjectDetectorYOLO("y"), ["run", "--help"], name="task")
    assert "--force" in capsys.readouterr().out


def test_every_object_detector_has_the_evaluate_command():
    assert ObjectDetectorYOLO.evaluate is ObjectDetector.evaluate
    assert getattr(ObjectDetector.evaluate, CLI_KIND) == "command"

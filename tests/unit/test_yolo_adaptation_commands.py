"""CLI routing and validation without loading YOLO models."""

import pytest

from collectra.cli import invoke

from collectra_yolo.tasks.object_detection import ObjectDetectorYOLO


@pytest.mark.parametrize("task,command", [(ObjectDetectorYOLO, "adapt-feature-fusion")])
def test_command_rejects_invalid_options_before_loading_models(tmp_path, task, command):
    source = tmp_path / "rgb.pt"
    source.write_bytes(b"placeholder")
    args = [command, str(source), "0"]
    with pytest.raises(ValueError, match="num_views"):
        invoke(task("detector"), args)
    assert source.read_bytes() == b"placeholder"

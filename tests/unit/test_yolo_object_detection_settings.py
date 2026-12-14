"""The YOLO detector takes its common settings from Collectra's shared parent."""

import sys
import warnings
from types import ModuleType

import pytest
from pydantic import ValidationError

from collectra.tasks.object_detection.base import ObjectDetector

from collectra_yolo.tasks.object_detection import ObjectDetectorYOLO

# --- the parent -------------------------------------------------------------------------


def test_the_yolo_detector_inherits_from_the_parent():
    assert issubclass(ObjectDetectorYOLO, ObjectDetector)


def test_the_shared_defaults():
    task = ObjectDetectorYOLO("d")
    assert task.resolution == 1280
    assert task.threshold == 0.25
    assert task.epochs == 100


def test_yolo_keeps_the_defaults_that_only_make_sense_for_it():
    assert (ObjectDetectorYOLO("d").batch, ObjectDetectorYOLO("d").learning_rate) == (
        16,
        0.01,
    )
    assert ObjectDetectorYOLO("d").weight_decay == 0.0005
    assert ObjectDetectorYOLO("d").iou == 0.7


@pytest.mark.parametrize(
    "bad",
    [
        {"threshold": 1.5},
        {"threshold": -0.1},
        {"resolution": 0},
        {"epochs": 0},
        {"batch": 0},
    ],
)
def test_settings_are_validated(bad):
    with pytest.raises(ValidationError):
        ObjectDetectorYOLO("d", **bad)


def test_settings_are_validated_when_assigned_too():
    task = ObjectDetectorYOLO("d")
    task.resolution = 640
    assert task.resolution == 640
    with pytest.raises(ValidationError):
        task.threshold = 2


# --- the resolution used when running ----------------------------------------------------


def test_running_uses_the_models_own_resolution_unless_one_was_chosen():
    assert ObjectDetectorYOLO("d").inference_resolution is None
    assert ObjectDetectorYOLO("d", resolution=640).inference_resolution == 640
    task = ObjectDetectorYOLO("d")
    task.resolution = 960
    assert task.inference_resolution == 960


# --- old names ---------------------------------------------------------------------------


def test_imgsz_is_still_accepted_as_resolution_with_a_warning():
    with pytest.warns(FutureWarning, match="imgsz.*deprecated.*resolution"):
        task = ObjectDetectorYOLO("d", imgsz=640)
    assert task.resolution == 640
    assert task.inference_resolution == 640
    assert not hasattr(task, "imgsz") or "imgsz" not in (task.model_extra or {})


def test_giving_both_names_is_an_error():
    with pytest.raises(ValueError, match="imgsz.*resolution"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ObjectDetectorYOLO("d", imgsz=640, resolution=320)


def test_lr0_is_still_accepted_by_yolo_as_learning_rate():
    with pytest.warns(FutureWarning, match="lr0.*deprecated.*learning_rate"):
        task = ObjectDetectorYOLO("d", lr0=0.02)
    assert task.learning_rate == 0.02


# --- unknown settings --------------------------------------------------------------------


def test_an_unknown_setting_is_reported_not_silently_ignored():
    with pytest.warns(UserWarning, match="epohcs") as caught:
        ObjectDetectorYOLO("labels", epohcs=3)
    message = str(caught[0].message)
    assert "'labels'" in message and "epochs" in message and "resolution" in message


def test_known_settings_and_pipeline_wiring_raise_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ObjectDetectorYOLO(
            "d",
            input="page",
            output=["a", "b"],
            resolution=1280,
            threshold=0.3,
            epochs=5,
            batch_size=2,
        )


# --- running -----------------------------------------------------------------------------


def test_yolo_inference_uses_the_shared_threshold_and_its_own_iou(image, monkeypatch):
    from tests.unit.test_yolo_task import FakeInferenceModel

    fake_ops = ModuleType("torchvision.ops")
    fake_ops.batched_nms = lambda *args, **kwargs: []
    monkeypatch.setitem(sys.modules, "torchvision", ModuleType("torchvision"))
    monkeypatch.setitem(sys.modules, "torchvision.ops", fake_ops)
    calls = []

    class Recording(FakeInferenceModel):
        def __init__(self, path):
            pass

        def __call__(self, *args, **kwargs):
            calls.append(kwargs)
            return super().__call__(*args, **kwargs)

    fake_models = ModuleType("ultralytics.models")
    fake_models.YOLO = Recording
    monkeypatch.setitem(sys.modules, "ultralytics.models", fake_models)
    task = ObjectDetectorYOLO("d", model="m.pt", threshold=0.4, iou=0.5, resolution=960)
    task.run(image)
    assert calls == [{"iou": 0.5, "conf": 0.4, "verbose": False, "imgsz": 960}]


# --- training: the shared settings are resolved from the task ------------------------------


def capture(monkeypatch):
    seen = {}

    def fake(task, inputs, trainer, **kwargs):
        seen.update(kwargs)
        return "trained"

    monkeypatch.setattr(
        "collectra_yolo.tasks.object_detection.run_training_command", fake
    )
    return seen


def test_training_takes_its_settings_from_the_task(monkeypatch):
    seen = capture(monkeypatch)
    task = ObjectDetectorYOLO(
        "d", epochs=7, batch=3, learning_rate=0.5, weight_decay=0.25, resolution=640
    )
    assert task.train(["x"]) == "trained"
    assert seen["epochs"] == 7 and seen["batch"] == 3
    assert seen["lr0"] == 0.5
    assert seen["weight_decay"] == 0.25
    assert seen["imgsz"] == 640


def test_training_uses_the_default_when_nothing_was_set(monkeypatch):
    seen = capture(monkeypatch)
    ObjectDetectorYOLO("d").train(["x"])
    assert seen["epochs"] == 100
    assert seen["imgsz"] == 1280


def test_a_value_given_to_train_beats_the_task(monkeypatch):
    seen = capture(monkeypatch)
    task = ObjectDetectorYOLO("d", epochs=7, learning_rate=0.5)
    task.train(["x"], epochs=2, learning_rate=0.1, resolution=320)
    assert seen["epochs"] == 2 and seen["lr0"] == 0.1
    assert seen["imgsz"] == 320


def test_train_still_accepts_the_old_names_with_a_warning(monkeypatch):
    seen = capture(monkeypatch)
    task = ObjectDetectorYOLO("d")
    with pytest.warns(FutureWarning, match="imgsz.*deprecated"):
        task.train(["x"], imgsz=256)
    assert seen["imgsz"] == 256
    with pytest.warns(FutureWarning, match="lr0.*deprecated"):
        task.train(["x"], lr0=0.3)
    assert seen["lr0"] == 0.3


def test_train_rejects_the_old_and_new_name_together(monkeypatch):
    capture(monkeypatch)
    with pytest.raises(ValueError, match="imgsz.*resolution"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ObjectDetectorYOLO("d").train(["x"], imgsz=1, resolution=2)

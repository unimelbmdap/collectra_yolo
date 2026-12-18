"""YOLO tasks for Collectra.

A pipeline file names them by these names, such as
``collectra_yolo.ObjectDetectorYOLO``. The classes are imported only when one is
used, so importing the package is quick and does not import Ultralytics.
"""

from importlib import import_module

_EXPORTS = {
    "YOLOTask": "collectra_yolo.tasks.base",
    "ObjectDetectorYOLO": "collectra_yolo.tasks.object_detection",
    "ImageClassifierYOLO": "collectra_yolo.tasks.image_classifier",
    "ImageSegmenterYOLO": "collectra_yolo.tasks.image_segmentation",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from error
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])

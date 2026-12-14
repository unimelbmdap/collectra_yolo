"""Images without objects are kept as background samples in YOLO detection training."""

from PIL import Image as PillowImage

from collectra import Image

from collectra_yolo.tasks.object_detection import ObjectDetectorYOLO


def test_yolo_background_image_gets_empty_label_and_is_trained(tmp_path):
    image_path = tmp_path / "background.jpg"
    PillowImage.new("RGB", (12, 12), "white").save(image_path)
    image = Image(name="image", data=image_path, partition="training")
    log = tmp_path / "log"
    log.mkdir()

    train, val = ObjectDetectorYOLO("detector")._prepare_assets(
        ["Palynomorph"], log, "validation", "", image
    )

    assert train == ["background.jpg"]
    assert val == []
    assert (log / "background.txt").read_text() == ""

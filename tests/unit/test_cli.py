"""The commands for YOLO datasets: ``convert`` and ``cluster``."""

import yaml
from typer.testing import CliRunner

from collectra_yolo.cli import app

runner = CliRunner()


def read_results(folder):
    return yaml.safe_load((folder / "results.yaml").read_text())


def test_convert_writes_a_results_folder_for_each_image(yolo_dataset, tmp_path):
    config, _ = yolo_dataset
    output = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "convert",
            "--config",
            str(config),
            "--format",
            "coll",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    folders = sorted((output / "images").iterdir())
    assert [folder.name for folder in folders] == [f"img_{i}.coll" for i in range(4)]
    for folder in folders:
        assert (folder / folder.name.replace(".coll", ".jpg")).is_file()


def test_convert_records_the_boxes_the_split_and_the_class_names(
    yolo_dataset, tmp_path
):
    config, _ = yolo_dataset
    output = tmp_path / "out"
    runner.invoke(
        app,
        [
            "convert",
            "--config",
            str(config),
            "--format",
            "coll",
            "--output",
            str(output),
        ],
    )
    train = read_results(output / "images" / "img_0.coll")
    assert train["collectra_results_metadata"]["validation"] is False
    assert train["specimen_sheet"] == {"type": "collectra.Image", "data": "img_0.jpg"}
    assert train["cat"] == {
        "type": "collectra.ImageCrop",
        "data": "img_0.jpg",
        "x_center": 0.5,
        "y_center": 0.5,
        "width_relative": 0.1,
        "height_relative": 0.2,
    }
    assert train["dog"]["x_center"] == 0.3
    validation = read_results(output / "images" / "img_3.coll")
    assert validation["collectra_results_metadata"]["validation"] is True


def test_convert_keeps_several_boxes_of_one_class_as_a_list(tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "a.jpg").write_bytes(b"x")
    (labels / "a.txt").write_text("0 0.1 0.1 0.1 0.1\n0 0.9 0.9 0.1 0.1\n")
    (tmp_path / "train.txt").write_text("images/a.jpg\n")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.dump({"train": "train.txt", "names": ["cat"]}))
    output = tmp_path / "out"
    runner.invoke(
        app,
        ["convert", "-c", str(config), "-f", "coll", "-o", str(output)],
    )
    cats = read_results(output / "images" / "a.coll")["cat"]
    assert [crop["x_center"] for crop in cats] == [0.1, 0.9]


def test_convert_reports_a_missing_config_file(tmp_path):
    result = runner.invoke(
        app,
        [
            "convert",
            "--config",
            str(tmp_path / "missing.yaml"),
            "--format",
            "coll",
            "--output",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 1
    assert "does not exist" in result.output
    assert not (tmp_path / "out").exists()


def test_convert_fails_with_an_exit_code_when_a_label_is_missing(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes(b"x")
    (tmp_path / "train.txt").write_text("images/a.jpg\n")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.dump({"train": "train.txt", "names": ["cat"]}))
    result = runner.invoke(
        app, ["convert", "-c", str(config), "-f", "coll", "-o", str(tmp_path / "out")]
    )
    assert result.exit_code == 1
    assert "Mismatch" in result.output
    assert "Traceback" not in result.output


def test_convert_finds_labels_when_a_parent_folder_is_called_images(tmp_path):
    root = tmp_path / "images" / "set"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "images" / "images_1.jpg").write_bytes(b"x")
    (root / "labels" / "images_1.txt").write_text("0 0.1 0.1 0.1 0.1\n")
    (root / "train.txt").write_text("images/images_1.jpg\n")
    config = root / "config.yaml"
    config.write_text(yaml.dump({"train": "train.txt", "names": ["cat"]}))
    output = tmp_path / "out"
    result = runner.invoke(
        app, ["convert", "-c", str(config), "-f", "coll", "-o", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert (output / "images" / "images_1.coll" / "results.yaml").is_file()


def make_results(folder, name, validation, **labels):
    path = folder / name
    path.mkdir(parents=True)
    results = {"collectra_results_metadata": {"validation": validation}}
    results["specimen_sheet"] = {"type": "collectra.Image", "data": "x.jpg"}
    results.update(labels)
    (path / "results.yaml").write_text(yaml.dump(results))


def cluster_config(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.dump({"names": ["cat", "dog", "bird"]}))
    return config


def test_cluster_counts_each_class_in_the_files_that_are_not_validation(tmp_path):
    results = tmp_path / "results"
    make_results(results, "a.coll", False, cat={"type": "t"}, dog=[{}, {}])
    make_results(results, "b.coll", False, cat={"type": "t"})
    make_results(results, "c.coll", True, cat={"type": "t"}, bird={"type": "t"})
    result = runner.invoke(
        app,
        [
            "cluster",
            "--config",
            str(cluster_config(tmp_path)),
            "--image-folder",
            str(results),
            "--format",
            "coll",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Total count for class 'cat': 2" in result.output
    assert "Total count for class 'dog': 2" in result.output
    assert "Total count for class 'bird': 0" in result.output


def test_cluster_can_count_the_validation_files_instead(tmp_path):
    results = tmp_path / "results"
    make_results(results, "a.coll", False, cat={"type": "t"})
    make_results(results, "c.coll", True, bird={"type": "t"})
    result = runner.invoke(
        app,
        [
            "cluster",
            "-c",
            str(cluster_config(tmp_path)),
            "-i",
            str(results),
            "-f",
            "coll",
            "--validation",
        ],
    )
    assert "Total count for class 'bird': 1" in result.output
    assert "Total count for class 'cat': 0" in result.output


def test_cluster_stops_when_the_config_file_is_missing(tmp_path):
    result = runner.invoke(
        app,
        [
            "cluster",
            "-c",
            str(tmp_path / "missing.yaml"),
            "-i",
            str(tmp_path),
            "-f",
            "coll",
        ],
    )
    assert result.exit_code == 1
    assert "does not exist" in result.output


def test_cluster_counts_a_class_that_is_not_in_the_config(tmp_path):
    results = tmp_path / "results"
    make_results(results, "a.coll", False, fox={"type": "t"})
    result = runner.invoke(
        app,
        [
            "cluster",
            "-c",
            str(cluster_config(tmp_path)),
            "-i",
            str(results),
            "-f",
            "coll",
        ],
    )
    assert "Total count for class 'fox': 1" in result.output


def test_convert_swaps_only_the_last_images_folder(tmp_path):
    (tmp_path / "images" / "images").mkdir(parents=True)
    (tmp_path / "images" / "labels").mkdir()
    (tmp_path / "images" / "images" / "a.jpg").write_bytes(b"x")
    (tmp_path / "images" / "labels" / "a.txt").write_text("0 0.1 0.1 0.1 0.1\n")
    (tmp_path / "train.txt").write_text("images/images/a.jpg\n")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.dump({"train": "train.txt", "names": ["cat"]}))
    result = runner.invoke(
        app, ["convert", "-c", str(config), "-f", "coll", "-o", str(tmp_path / "out")]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "images" / "a.coll" / "results.yaml").is_file()

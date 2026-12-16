"""Commands for datasets in the YOLO format."""

import re
import shutil
import traceback
from datetime import datetime
from pathlib import Path
from typing import Annotated

import pytz
import typer as tp
import yaml
from rich import print
from rich.progress import track

app = tp.Typer()


def get_files(config: dict) -> list[dict[str, str]]:
    files = []
    parent_dir = Path(config.get("parent_dir", "."))
    train_file = parent_dir / config.get("train", "")
    if train_file.is_file():
        with open(train_file, "r") as file:
            files.extend(
                [
                    {"path": parent_dir / line.strip(), "split": "train"}
                    for line in file
                    if line.strip()
                ]
            )
    val_file = parent_dir / config.get("val", "")
    if val_file.is_file():
        with open(val_file, "r") as file:
            files.extend(
                [
                    {"path": parent_dir / line.strip(), "split": "val"}
                    for line in file
                    if line.strip()
                ]
            )
    return files


def get_label_paths(config: dict, files: list[dict[str, str]]) -> list[Path]:
    label_paths = []
    for file in files:
        file_str = re.sub(r"\.(jpg|png)$", ".txt", str(file["path"]))
        file_str = file_str.replace("images", "labels")
        label_path = Path(file_str)
        if label_path.exists():
            label_paths.append(label_path)
        else:
            print(f"Label file not found for image: {file['path']}")
            print(f"Expected label path: {label_path}")
    if len(label_paths) != len(files):
        raise ValueError("Mismatch between number of image files and label files.")
    return label_paths


def convert_files(config: dict) -> None:
    files = get_files(config)
    names = config.get("names", [])
    output_dir = Path(config.get("output_dir", "output"))
    format = re.sub(r"[^0-9a-zA-Z]+", "", config.get("format", "grapto").lower())
    label_paths = get_label_paths(config, files)
    for index in track(range(len(files)), description="Converting files"):
        image = Path(files[index]["path"])
        results_yaml = {
            "collectra_results_metadata": {
                "timestamp": datetime.now(pytz.utc).isoformat(),
                "validation": files[index]["split"] == "val",
            },
            "specimen_sheet": {"type": "collectra.Image", "data": image.name},
        }
        label_path = label_paths[index]
        bbox = []
        with open(label_path, "r") as f:
            bboxes = [line.strip() for line in f if line.strip()]
        for bbox in bboxes:
            class_id, x_center, y_center, width_relative, height_relative = bbox.split(
                " "
            )
            class_name = names[int(class_id)]
            item_dimensions = {
                "type": "collectra.ImageCrop",
                "data": image.name,
                "x_center": float(x_center),
                "y_center": float(y_center),
                "width_relative": float(width_relative),
                "height_relative": float(height_relative),
            }
            if class_name not in results_yaml:
                results_yaml[class_name] = [item_dimensions]
            else:
                results_yaml[class_name].append(item_dimensions)
        for key in results_yaml:
            if (
                key not in ["collectra_results_metadata", "specimen_sheet"]
                and len(results_yaml[key]) == 1
            ):
                results_yaml[key] = results_yaml[key][0]

        output_path = (
            output_dir
            / "images"
            / image.name.replace(".jpg", f".{format}").replace(".png", f".{format}")
        )
        output_path.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, output_path / image.name)
        with open(output_path / "results.yaml", "w") as f:
            for key in results_yaml:
                f.write(
                    yaml.dump(
                        {key: results_yaml[key]},
                        default_flow_style=False,
                        sort_keys=False,
                    )
                )
                f.write("\n")


@app.command()
def convert(
    yolo_config: Annotated[
        Path, tp.Option("--config", "-c", help="Path to YOLO configuration file")
    ],
    format: Annotated[
        str,
        tp.Option(
            "--format", "-f", help="File format, only 'yolo' is supported currently"
        ),
    ],
    output_dir: Annotated[
        Path, tp.Option("--output", "-o", help="Output directory for converted files")
    ],
):
    """Convert YOLO formatted dataset to Collectra format
    Args:
        yolo_config (Path): Path to YOLO configuration file
    """
    try:
        yolo_config = Path(yolo_config)
        if not yolo_config.exists():
            raise FileNotFoundError(
                f"YOLO configuration file '{yolo_config}' does not exist."
            )
        with open(yolo_config, "r") as file:
            config = yaml.safe_load(file)
            config["format"] = format
            config["output_dir"] = output_dir
            config["parent_dir"] = yolo_config.parent
            convert_files(config)
    except Exception as e:
        traceback.print_exc()
        print(f"Error: {e}")


@app.command()
def cluster(
    yolo_config: Annotated[
        Path, tp.Option("--config", "-c", help="Path to YOLO configuration file")
    ],
    image_folder: Annotated[
        Path, tp.Option("--image-folder", "-i", help="Path to image folder")
    ],
    format: Annotated[str, tp.Option("--format", "-f", help="File format")],
    is_file_for_validation: Annotated[
        bool, tp.Option("--validation", "-v", help="Is file for validation")
    ] = False,
):
    yolo_config = Path(yolo_config)
    if not yolo_config.exists():
        raise FileNotFoundError(
            f"YOLO configuration file '{yolo_config}' does not exist."
        )

    with open(yolo_config, "r") as file:
        config = yaml.safe_load(file)

    class_counts = {name: 0 for name in config.get("names", [])}
    num_training_files = 0
    num_validation_files = 0
    for image in image_folder.glob(f"*.{format}"):
        results_yaml_path = ""
        if image.is_dir():
            results_yaml_path = image / "results.yaml"
        elif image.is_file():
            results_yaml_path = image / "results.yaml"
        with open(results_yaml_path, "r") as file:
            results_yaml = yaml.safe_load(file)

        validation = results_yaml["collectra_results_metadata"]["validation"]
        if validation != is_file_for_validation:
            num_training_files += 1
            continue

        num_validation_files += 1

        for key in results_yaml:
            if key not in ["collectra_results_metadata", "specimen_sheet"]:
                label = results_yaml[key]
                if key not in class_counts:
                    class_counts[key] = 0
                if isinstance(label, list):
                    class_counts[key] += len(label)
                else:
                    class_counts[key] += 1

    for class_name, count in class_counts.items():
        print(f"Total count for class '{class_name}': {count}")

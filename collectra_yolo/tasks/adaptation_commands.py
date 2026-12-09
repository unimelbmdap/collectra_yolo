"""CLI command for adapting YOLO checkpoints to aligned RGB views."""

from pathlib import Path

from collectra.cli import command
from collectra.tasks.object_detection.adaptation_commands import (
    _check_fusion,
    _output_path,
)


class YOLOAdaptationCommands:
    @command
    def adapt_feature_fusion(
        self,
        input_model: Path,
        num_views: int,
        output: Path | None = None,
        reference_view: int = 0,
        hidden_dim: int = 64,
        overwrite: bool = False,
        validate: bool = True,
    ) -> Path:
        """Add a shared RGB backbone and attention across aligned views."""
        destination = _output_path(input_model, output, num_views, "fusion", overwrite)
        if Path(input_model).suffix.lower() != ".pt":
            raise ValueError("Input must be an RGB YOLO .pt checkpoint")
        _check_fusion(num_views, reference_view, hidden_dim)
        from .feature_fusion import (
            expand_yolo_feature_fusion,
            validate_saved_model,
        )

        expand_yolo_feature_fusion(
            input_model, destination, num_views, reference_view, hidden_dim
        )
        if validate:
            validate_saved_model(destination, num_views)
        print(f"Saved: {destination}")
        return destination

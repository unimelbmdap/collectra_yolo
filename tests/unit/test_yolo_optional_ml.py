"""Pipelines with YOLO tasks open in the viewer when Torch cannot be installed."""

import subprocess
import sys
import textwrap


def test_gui_and_pipeline_discovery_with_ml_backends_unavailable():
    script = textwrap.dedent("""
        import importlib.abc
        import sys
        import tempfile
        from pathlib import Path

        blocked = {'torch', 'torchvision', 'timm', 'rfdetr', 'transformers', 'onnxruntime', 'ultralytics', 'drawyolo', 'ensemble_boxes', 'numba', 'llvmlite', 'llmloader', 'pydantic_ai', 'sam3'}
        class WithoutML(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in blocked:
                    raise ModuleNotFoundError(fullname, name=fullname.split('.')[0])
        sys.meta_path.insert(0, WithoutML())

        import cappa
        import yaml
        from collectra import Pipeline
        from collectra.cli import invoke
        from collectra.gui.backend import GUIBackend

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = {'collectra_pipeline_metadata': {'name': 'Viewer', 'ext': 'collectra', 'version': '1'}}
            for name, kind in [
                ('yolo', 'object_detection.ObjectDetectorYOLO'),
                ('classifier_yolo', 'image_classifier.ImageClassifierYOLO'),
                ('seg_yolo', 'image_segmentation.ImageSegmenterYOLO'),
            ]:
                config[name] = {'type': 'collectra_yolo.tasks.' + kind, 'model': 'unused.pt'}
            pipeline_path = root / 'pipeline.yaml'
            pipeline_path.write_text(yaml.safe_dump(config))
            pipeline = Pipeline.from_file(pipeline_path)
            pipeline._ensure_workflow_connected()
            assert {type(task).__module__ for task in pipeline.cli_tasks().values()} == {
                'collectra_yolo.tasks.object_detection',
                'collectra_yolo.tasks.image_classifier',
                'collectra_yolo.tasks.image_segmentation',
            }
            assert pipeline.gui_graph()['nodes']
            try:
                invoke(pipeline, ['gui', '--help'])
            except cappa.HelpExit:
                pass
            api = GUIBackend(pipeline)
            assert api.get_pipeline_graph()['success']
        assert not (blocked & set(sys.modules))
    """)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr

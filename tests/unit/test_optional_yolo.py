"""Core workflows remain usable when YOLO dependencies are absent."""

import subprocess
import sys
import textwrap


def test_core_and_help_without_yolo_dependencies():
    script = textwrap.dedent("""
        import importlib.abc
        import sys
        import tempfile
        from pathlib import Path

        class WithoutYOLO(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'ultralytics', 'drawyolo'}:
                    raise ModuleNotFoundError(fullname, name=fullname.split('.')[0])

        sys.meta_path.insert(0, WithoutYOLO())
        import cappa
        from PIL import Image as PILImage
        from collectra import (
            Image, LineDetectorRLSA,
            ImageClassifierTorchvision, ObjectDetectorRFDETR,
        )
        from collectra_yolo.tasks.object_detection import ObjectDetectorYOLO
        from collectra_yolo.tasks.image_classifier import ImageClassifierYOLO
        from collectra.cli import invoke

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'page.png'
            PILImage.new('RGB', (80, 80), 'white').save(path)
            assert LineDetectorRLSA('lines').run(Image(name='page', data=path))
            for cls in [ObjectDetectorYOLO, ImageClassifierYOLO]:
                task = cls('task', model='unused.pt')
                try:
                    invoke(task, ['train', '--help'], name='task')
                except cappa.HelpExit:
                    pass
                else:
                    raise AssertionError('Expected help exit')
                for operation in [task._load, task._init_model, task._train]:
                    try:
                        operation()
                    except ImportError as error:
                        assert 'pip install ultralytics' in str(error)
                    else:
                        raise AssertionError('Expected optional dependency error')
            try:
                ObjectDetectorYOLO('detector')._preview_assets(Path(folder), [])
            except ImportError as error:
                assert 'pip install drawyolo' in str(error)
            else:
                raise AssertionError('Expected drawyolo dependency error')
        assert 'ultralytics' not in sys.modules
        assert 'drawyolo' not in sys.modules
    """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr

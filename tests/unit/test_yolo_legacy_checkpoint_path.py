"""Checkpoints saved before the split name collectra's module for their classes."""

import subprocess
import sys
import textwrap


def test_a_checkpoint_naming_the_old_module_loads_without_it():
    script = textwrap.dedent("""
        import importlib
        import importlib.abc
        import pickle
        import sys

        OLD = "collectra.tasks.object_detection.yolo_feature_fusion"

        class Gone(importlib.abc.MetaPathFinder):
            # What collectra looks like once it has dropped its yolo modules.
            def find_spec(self, name, path, target=None):
                if name == OLD:
                    raise ModuleNotFoundError(name)

        sys.meta_path.insert(0, Gone())

        from collectra_yolo.tasks import feature_fusion

        attention = feature_fusion.ViewAttention(4, 2, 0, 8)
        feature_fusion.ViewAttention.__module__ = OLD
        saved = pickle.dumps(attention)
        feature_fusion.ViewAttention.__module__ = feature_fusion.__name__

        loaded = pickle.loads(saved)
        assert type(loaded) is feature_fusion.ViewAttention
        assert importlib.import_module(OLD) is feature_fusion
        """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr

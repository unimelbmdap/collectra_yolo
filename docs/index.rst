collectra_yolo
==============

YOLO tasks for `Collectra <https://unimelbmdap.github.io/collectra>`_, built on
`Ultralytics <https://www.ultralytics.com/>`_. This package adds object
detection, image classification and segmentation with YOLO models to Collectra
pipelines. It is a separate package because Ultralytics is licensed under
AGPL-3.0.

Install it into the same environment as Collectra:

.. code-block:: bash

    pip install git+https://github.com/unimelbmdap/collectra.git
    pip install git+https://github.com/unimelbmdap/collectra_yolo.git

The tasks keep the names they had inside Collectra, so a pipeline file written
for Collectra runs the same once this package is installed. See the
`Collectra documentation <https://unimelbmdap.github.io/collectra>`_ for
everything else about pipelines.

.. toctree::
   :maxdepth: 2
   :caption: Tasks

   tasks/object_detection_yolo
   yolo_classifier

Ultralytics is available under AGPL-3.0 or separately negotiated commercial
terms. Check its `licence <https://www.ultralytics.com/license>`_ before you
use this package, because the tasks here combine with it.

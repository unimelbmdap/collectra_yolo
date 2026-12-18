collectra_yolo
==============

YOLO tasks for `Collectra <https://unimelbmdap.github.io/collectra>`_, built on
`Ultralytics <https://www.ultralytics.com/>`_. This package adds object
detection, image classification and segmentation with YOLO models to Collectra
pipelines. It is a separate package because Ultralytics is licensed under
AGPL-3.0.

Install it from PyPI. This also installs Collectra with its ML extra:

.. code-block:: bash

    pip install collectra_yolo

A pipeline file names the tasks ``collectra_yolo.ObjectDetectorYOLO``,
``collectra_yolo.ImageClassifierYOLO`` and ``collectra_yolo.ImageSegmenterYOLO``.
A pipeline file written when they were part of Collectra, which names them
``collectra.ObjectDetectorYOLO`` and so on, runs the same once this package is
installed. See the
`Collectra documentation <https://unimelbmdap.github.io/collectra>`_ for
everything else about pipelines.

.. toctree::
   :maxdepth: 2
   :caption: Tasks

   tasks/object_detection_yolo
   yolo_classifier

collectra_yolo is released under the AGPL-3.0-or-later licence. It uses
Ultralytics, which is also AGPL-3.0, or available under a paid Ultralytics
Enterprise License. Check `their terms
<https://www.ultralytics.com/license>`_ before you use it.

Collectra is released under Apache-2.0, and parts of this package were copied
from it.

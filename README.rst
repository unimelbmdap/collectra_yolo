collectra_yolo
==============

YOLO tasks for `Collectra <https://github.com/unimelbmdap/collectra>`_, built on
`Ultralytics <https://www.ultralytics.com/>`_.

Collectra builds reusable pipelines for extracting data from collection images.
This package adds the tasks that use YOLO models. It lives in its own package
because Ultralytics is licensed under AGPL-3.0, and Collectra is not.

Tasks
-----

- ``collectra.ObjectDetectorYOLO`` (also ``collectra.ObjectDetectionYOLO``)
- ``collectra.ImageClassifierYOLO``
- ``collectra.ImageSegmenterYOLO`` (also ``collectra.ImageSegmentationYOLO``)

They keep the names they had inside Collectra, so a pipeline file written for
Collectra runs the same once this package is installed. If it is not installed,
Collectra reports that the task is not found.

Installation
------------

Install both packages together:

.. code-block:: bash

    pip install "collectra[ml] @ git+https://github.com/unimelbmdap/collectra.git" \
        "collectra_yolo @ git+https://github.com/unimelbmdap/collectra_yolo.git"

Collectra finds the tasks on its own.

Licensing
---------

collectra_yolo is released under the AGPL-3.0-or-later licence. It uses
Ultralytics, which is also AGPL-3.0, or available under a paid commercial
licence from Ultralytics. Check `their terms
<https://www.ultralytics.com/license>`_ before you use it.

Collectra is released under Apache-2.0, and parts of this package were copied
from it.

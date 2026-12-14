collectra_yolo
==============

YOLO tasks for `Collectra <https://unimelbmdap.github.io/collectra>`_, built on
`Ultralytics <https://www.ultralytics.com/>`_. This package adds object
detection, image classification and segmentation with YOLO models to Collectra
pipelines. It is a separate package because Ultralytics is licensed under
AGPL-3.0.

Install both packages together:

.. code-block:: bash

    pip install "collectra[ml] @ git+https://github.com/unimelbmdap/collectra.git" \
        "collectra_yolo @ git+https://github.com/unimelbmdap/collectra_yolo.git"

The tasks keep the names they had inside Collectra, so a pipeline file written
for Collectra runs the same once this package is installed. See the
`Collectra documentation <https://unimelbmdap.github.io/collectra>`_ for
everything else about pipelines.

.. toctree::
   :maxdepth: 2
   :caption: Tasks

   tasks/object_detection_yolo
   yolo_classifier

collectra_yolo is licensed under the GNU Affero General Public License
version 3 or later (AGPL-3.0-or-later), because it combines with Ultralytics,
which is available under AGPL-3.0 or separately negotiated commercial terms.
Check its `licence <https://www.ultralytics.com/license>`_ before you use this
package. Collectra itself is licensed under Apache-2.0, and parts of this
package were copied from it.

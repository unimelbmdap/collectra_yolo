collectra_yolo
==============

.. start-badges

|testing badge| |docs badge| |black badge| |license badge|

.. |testing badge| image:: https://github.com/unimelbmdap/collectra_yolo/actions/workflows/testing.yml/badge.svg
    :target: https://github.com/unimelbmdap/collectra_yolo/actions

.. |docs badge| image:: https://github.com/unimelbmdap/collectra_yolo/actions/workflows/docs.yml/badge.svg
    :target: https://unimelbmdap.github.io/collectra_yolo

.. |black badge| image:: https://img.shields.io/badge/code%20style-black-000000.svg
    :target: https://github.com/psf/black

.. |license badge| image:: https://img.shields.io/badge/licence-AGPL--3.0--or--later-blue.svg
    :target: https://www.gnu.org/licenses/agpl-3.0.html

.. end-badges

YOLO tasks for `Collectra <https://github.com/unimelbmdap/collectra>`_, built on
`Ultralytics <https://www.ultralytics.com/>`_.

Collectra builds reusable pipelines for extracting data from collection images.
This package adds the tasks that use YOLO models. It lives in its own package
because Ultralytics is licensed under AGPL-3.0, and Collectra is not.

Tasks
-----

.. list-table::
   :header-rows: 1
   :widths: 35 40 25

   * - Task
     - What it does
     - Also known as
   * - ``collectra.ObjectDetectorYOLO``
     - Finds regions of an image, such as labels
     - ``collectra.ObjectDetectionYOLO``
   * - ``collectra.ImageClassifierYOLO``
     - Sorts images into classes, such as kinds of label
     -
   * - ``collectra.ImageSegmenterYOLO``
     - Outlines each object of a kind, such as each specimen
     - ``collectra.ImageSegmentationYOLO``

They keep the names they had inside Collectra, so a pipeline file written for
Collectra runs the same once this package is installed. Without it, Collectra
cannot run a pipeline that uses them.

Installation
------------

Install both packages together:

.. code-block:: bash

    pip install "collectra[ml] @ git+https://github.com/unimelbmdap/collectra.git" \
        "collectra_yolo @ git+https://github.com/unimelbmdap/collectra_yolo.git"

Collectra finds the tasks on its own.

Usage
-----

Use a task as you would any other Collectra task. In a pipeline file:

.. code-block:: yaml

    detect_labels:
      type: collectra.ObjectDetectorYOLO
      model: models/labels.pt
      input: image
      output: [label]

Then run or train it from the command line:

.. code-block:: bash

    collectra --pipeline pipeline.yaml task detect_labels run images --output results
    collectra --pipeline pipeline.yaml task detect_labels train training-data --epochs 20

The `documentation <https://unimelbmdap.github.io/collectra_yolo>`_ describes the
settings and commands of each task.

Datasets in the YOLO format
---------------------------

The ``collectra_yolo`` command has two commands for a dataset in the YOLO
format, with a config file that lists the images and class names:

.. code-block:: bash

    collectra_yolo convert --config dataset.yaml --format arb --output converted
    collectra_yolo cluster --config dataset.yaml --image-folder converted/images --format arb

``convert`` writes a Collectra results folder for each image, with the boxes
from its label file. It finds the label file by swapping the last ``images``
folder in the image's path for ``labels``. ``--format`` is the extension of those folders. ``cluster``
counts the objects of each class in a folder of results. It counts the files that
are not for validation, or, with ``--validation``, the files that are.

Development
-----------

.. code-block:: bash

    git clone https://github.com/unimelbmdap/collectra_yolo.git
    cd collectra_yolo
    uv sync --group dev
    uv run pytest

Licensing
---------

collectra_yolo is released under the AGPL-3.0-or-later licence. It uses
Ultralytics, which is also AGPL-3.0, or available under a paid Ultralytics
Enterprise License. Check `their terms
<https://www.ultralytics.com/license>`_ before you use it.

Collectra is released under Apache-2.0, and parts of this package were copied
from it.

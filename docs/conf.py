# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------

project = "collectra_yolo"
copyright = "2026, Melbourne Data Analytics Platform"
author = "Robert Turnbull, Natalia Orel, James Quang"
release = "0.1.0"


# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx_rtd_theme",
    "sphinx.ext.githubpages",
    "sphinx_copybutton",
    # Task cards (collectra-task), built from the installed tasks.
    "collectra.sphinx",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"

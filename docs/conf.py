# Add path to your project
import os
import sys

sys.path.insert(
    0, os.path.abspath("..")
)  # Adjust this path to point to your project root

# Project information
project = "FRAME"
copyright = ""
author = "George Tsoukalas, Rahul Saha, Sabrina Reguyal, Amitayush Thakur"

# Extensions
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
]

# Napoleon settings for docstrings
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True

# HTML theme settings
html_theme = "sphinx_rtd_theme"

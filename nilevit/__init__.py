"""Nile-ViT: multimodal compound climate-extreme detection."""

import contextlib

# Must be the very first import: fixes PROJ paths on Windows systems
# with conflicting PostgreSQL/PostGIS installations. See nilevit/_environment.py.
from nilevit import _environment  # noqa: F401

# Windows: pyarrow must load before torch. torch 2.5 puts an older msvcp140.dll on the
# DLL path, and pyarrow >= 20 then dies with "access violation" on import (or later,
# silently, inside pandas/datasets). Importing it first makes it bind its own runtime.
with contextlib.suppress(ImportError):  # pyarrow is a core dependency; never expected
    import pyarrow  # noqa: F401

__version__ = "0.1.0"
__all__ = ["__version__"]

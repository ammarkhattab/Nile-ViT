"""Shared pytest setup.

Import pyarrow before any test module imports torch: on Windows, torch 2.5 loads an
older msvcp140.dll and pyarrow >= 20 then crashes the process with "access violation"
(see nilevit/__init__.py).
"""

import pyarrow  # noqa: F401

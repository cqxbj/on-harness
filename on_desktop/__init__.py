"""On Harness desktop frontend, built with Flet.

The public runtime lives in :mod:`on_core.session`; this package is the desktop
shell around the ``SessionRuntime`` and ``UIBridge`` contract.
"""

from on_core.version import DISPLAY_VERSION, __version__

__all__ = ["DISPLAY_VERSION", "__version__"]

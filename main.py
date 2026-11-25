"""Entry point used by ``flet build`` for the macOS app bundle.

The normal development command is ``python -m on_desktop``. Flet's packager
expects a ``main.py`` file in the app root, so this wrapper starts the same app
through the public desktop entry point.
"""

from on_desktop.app import main

main()

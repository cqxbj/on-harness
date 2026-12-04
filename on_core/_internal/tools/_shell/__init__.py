"""Shell execution machinery owned by the shell tool.

Not model-facing: ``executor.py`` selects the backend and owns process
lifecycle, ``seatbelt.py`` adds the macOS sandbox, and ``environment.py``
captures the login-shell environment. Only the tool layer imports this package;
``SessionRuntime`` reaches the shell backend through ``ToolManager``.
"""

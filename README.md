# on-harness

A local-first AI coding agent with a Flet desktop app. The model reads and
edits workspace files, runs shell commands, and streams reasoning and tool
results back to the UI.

> Learning/demo project — not a production security sandbox.

## Install & Run

Requires Python 3.11+.

```bash
python -m pip install -r requirements.txt
python -m on_desktop
```

First launch asks for the model, API key, and optional base URL. Settings are
saved to `~/.config/on-harness/`.
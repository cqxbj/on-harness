# on-harness

An AI coding-agent harness written from scratch in Python as a learning
project, with a Flet desktop app. Currently requires an OpenAI-compatible
API.

## Install & Run

Requires Python 3.11+.

```bash
python -m pip install -r requirements.txt
python -m on_desktop
```

First launch asks for the model, API key, and optional base URL. Settings are
saved to `~/.config/on-harness/`.
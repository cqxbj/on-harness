# On Harness

**A coding-agent harness built from scratch in Python** 

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white&amp;style=flat-square" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Flet-1.x-02569B?style=flat-square" alt="Flet 1.x">
  <img src="https://img.shields.io/badge/API-OpenAI--compatible-412991?style=flat-square" alt="OpenAI-compatible APIs">
  <img src="https://img.shields.io/badge/status-early%20development-orange?style=flat-square" alt="Early development">
</p>

## What this is

On Harness is a coding-agent harness built from scratch in Python: a runtime
that drives an OpenAI-compatible model through a turn loop — tool dispatch,
permissions, context management, subagents — with a Flet desktop app on top.
Both are under active development.

## How it fits together

```
Host / Desktop / TUI
   |                  ^
   | commands         | UIBridge events
   | snapshot()       |
   v                  |
+--------------------------+
|          Session         |   public API only
+------------+-------------+
             |
             | delegates
             v
+--------------------------+
|      SessionRuntime      |   on_core._internal.session.runtime
| llm    | context | tools |
| policy | config | prompt |
|           ...            |
+------------+-------------+
             |
             v
+--------------------------+
|         run_turn         |
|        agent loop        |
+--------------------------+
```

`on_core` never imports Flet. A public `Session` is one conversation, not an
application: the desktop host owns the window, settings, and persistence, and
talks to the private runtime through this facade. Child subagents are separate
runtimes with their own context and model loop.

<p align="center">
  <img src="assets/home.png" alt="On Harness desktop app" width="860">
</p>

## What's already working

- **Turn loop and tools.** Streams model output and runs the built-in `read`,
  `write`, `edit`, `glob`, `grep`, `shell`, `web_search`, and `web_fetch` tools,
  with bounded output.
- **Web access (opt-in).** Each conversation has a **Web** toggle in the
  composer; new conversations start with it off, so the model sees
  `web_search: off` and web tool calls are rejected by a policy hook (the tools
  stay in the schema to keep the request prefix stable). Turn it on to use
  `web_search` (keyless `ddgs` metasearch) and `web_fetch` (one public URL as
  bounded Markdown via `httpx` + `trafilatura`). Both are read-only and run in
  `build` and `plan`. Queries and fetched pages go to public search engines and
  websites, so they are not private; fetch refuses localhost/private hosts and
  caps size, redirects, and time. No JavaScript rendering, PDFs, or login pages.
- **Permission layer.** Every call passes a `pre_tool_use` check: `build` runs
  file tools and sandboxed shells, `plan` is read-only.
- **Shell sandbox.** macOS seatbelt confinement; the default `require` mode
  fails closed without a usable sandbox.
- **Isolated subagents.** Child sessions run in parallel batches of three with
  their own context; `explore` is read-only and returns a single report.
- **Skills and compaction.** Project skills override user skills and load on
  demand; long conversations compact at a configurable context-window threshold.
- **Declarative desktop UI.** Streaming transcript, several independent
  in-memory conversations per window, and settings for connection, shell, and
  appearance. No saved history yet.

## Getting started

Requires Python 3.11+.

```bash
python -m pip install -r requirements.txt
python -m on_desktop
```

On first launch, enter a model, API key, and optional base URL. Any
OpenAI-compatible endpoint works. Settings are stored outside the repository,
in the per-user config directory:

- macOS / Linux: `~/.config/on-harness/` (or `$XDG_CONFIG_HOME/on-harness/`)
- Windows: `%APPDATA%\on-harness\`

That directory contains:

- `config.json` — connection and runtime: API key, `base_url`, model, context
  window, compaction threshold, and `shell_backend_mode` (`require` by default)
- `desktop.json` — window, appearance, and workspace

`config.example.json` and `on_desktop/desktop.example.json` show the two file
shapes. Desktop `workspace: null` means "use the current working directory";
set it to an absolute path to pin a different workspace.

To build a packaged macOS app (full Xcode required):

```bash
flet build macos
```

Flet builds from the repository root so `main.py` can import both packages, but
`[tool.flet.app].exclude` keeps the bundle scoped to `on_desktop` and its core
dependency. Future frontends such as `on_tui/`, tests, docs, and local demo
directories are not packaged.

## Status and scope

This is an early preview, not a production product. Both the core runtime
(agent loop, tools, permissions, sandboxing) and the desktop UI are under
active development and will keep being optimized.

The sandbox is a practical boundary for a local coding agent, not a security
product: reads outside the denied paths remain allowed, and macOS confinement
depends on the deprecated-but-still-available `sandbox-exec` binary. Do not
point it at untrusted code.

Planned next: a Linux sandbox backend, more provider compatibility checks, and
packaging polish. Saved history, multi-session browsing, and headless runs are
deliberately out of scope for now.


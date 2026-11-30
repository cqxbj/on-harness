# On Harness

**A coding-agent harness built from scratch in Python** 

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white&amp;style=flat-square" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Flet-1.x-02569B?style=flat-square" alt="Flet 1.x">
  <img src="https://img.shields.io/badge/API-OpenAI--compatible-412991?style=flat-square" alt="OpenAI-compatible APIs">
  <img src="https://img.shields.io/badge/status-early%20development-orange?style=flat-square" alt="Early development">
</p>

> **Status: early development.** Both the core runtime and the desktop UI are
> under active development and will keep being optimized; interfaces may break
> between commits.

## What this is

On Harness is a learning project for building a coding-agent harness from
scratch in Python. The goal is to understand how the pieces fit together — the
turn loop, tool dispatch, permissions, context management, subagents, and the
UI boundary — by implementing them directly instead of importing an agent
framework.

The OpenAI SDK handles streaming chat completions and Flet provides the desktop
toolkit. The runtime in between is implemented in this repository.

<p align="center">
  <img src="assets/screenshot.png" alt="On Harness desktop app" width="860">
</p>

## How it fits together

```
on_desktop/           Flet UI: declarative components, pure reducers
      │  commands            ▲  UIBridge events
      ▼                      │
on_core/session.py    public session contract (one conversation)
      │
      ▼
on_core/_internal/    private runtime: turn loop, tools, permissions,
                      shell/sandbox, skills, context, prompts
```

`on_core` never imports Flet. A `SessionRuntime` is one conversation, not an
application: the desktop host owns the window, settings, and persistence, and
talks to the runtime through a documented public contract. Child subagents are
separate runtimes with their own context and model loop.

## What's already working

**The turn loop and tools.** A session streams model output, assembles streamed
tool calls, executes the built-in tools (`read`, `write`, `edit`, `glob`,
`grep`, `shell`), and feeds results back until the model stops or the step
limit is reached. Tool output is bounded at the source, so a huge file or a
runaway command cannot silently consume the context window.

**A permission layer, not a prompt instruction.** Every call passes through a
built-in `pre_tool_use` hook. Declared path arguments are validated as written:
absolute paths, protected components such as `.git`, and a separate action for
targets outside the workspace (allow, confirm, or deny). `build` runs file
tools and routes shells through the sandbox; `plan` is read-only and denies
mutating tools before the path check.

**A real shell boundary.** On macOS, commands run under a seatbelt
(`sandbox-exec`) profile: writes only under the workspace and temp roots,
credential paths denied, network allowed. The default `require` mode fails
closed when no usable sandbox exists; `auto` and `off` are explicit opt-outs.
The command string is never parsed for safety — destructive patterns are only a
confirmation rail.

**Isolated subagents.** Only the primary session gets the `subagent` tool.
Children run in parallel batches of three with their own context, hooks, and
model loop; `explore` is read-only. A child's output returns only as the
parent's final tool result, and children never receive the `subagent` tool
themselves.

**Skills and context.** Project skills override user skills. Only names and
descriptions enter the system prompt; the body is loaded on demand through a
read-only `skill` tool, together with a bounded view of its bundled files. Long
conversations compact at a configurable percentage of the context window. The
system prompt depends only on the agent profile, so switching approval mode
does not invalidate the provider's prefix cache.

**A declarative desktop UI.** Streaming, tool grouping, and turn folding are
pure state transitions in `view.py`; the host pushes events into that state and
never patches rendered controls. Settings cover the connection, shell backend,
and appearance. One foreground session per window, no saved history or
background runs.

## Design notes

- **Regex is not a security boundary.** Shell text is scanned heuristically,
  but confinement comes from the sandbox backend and `require` fails closed.
  This is the difference between a warning and a boundary.
- **The context window is a budget.** Every tool has an output cap; shell
  retention keeps a head and a tail with a truncation marker in constant
  memory; compaction is driven by measured usage against the configured
  context window.
- **Subagents return reports, not conversations.** The parent gets one result
  per child, which keeps the main context clean and makes recursion impossible
  by construction.
- **The UI is a client of the runtime.** Reducers own display state, the host
  owns lifecycle and persistence, and the core has no Flet dependency. The same
  session contract could drive another frontend.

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

`config.example.json` shows the shape.

To build a packaged macOS app (full Xcode required):

```bash
flet build macos
```

## Project layout

| Path | Role |
| --- | --- |
| `on_core/session.py` | Public session boundary: turn loop, UI events, subagent batches |
| `on_core/_internal/` | Private runtime: tools, permissions, shell, skills, context, hooks, prompts |
| `on_desktop/` | Flet desktop app: composition root, reducers, theme, settings |
| `main.py` | Entry point used by `flet build` |
| `config.example.json` | Sample runtime configuration |

## Status and scope

This is an early preview and a learning project, not a production product.
Both the core runtime (agent loop, tools, permissions, sandboxing) and the
desktop UI are under active development and will keep being optimized.

The sandbox is a practical boundary for a local coding agent, not a security
product: reads outside the denied paths remain allowed, and macOS confinement
depends on the deprecated-but-still-available `sandbox-exec` binary. Do not
point it at untrusted code.

Planned next: a Linux sandbox backend, more provider compatibility checks, and
packaging polish. Saved history, multi-session browsing, and headless runs are
deliberately out of scope for now.


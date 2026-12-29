# pi-memory

Pi extension: persistent global + per-project memory.

## What it does

- Stores memories in JSON files (global or project-local).
- Injects all memories into the system prompt on every request.
- Users can save memories via `/remember` command.
- **The model can save memories itself** via the `remember` tool (with scope parameter).

## Config

Memories are stored in:
- `~/.pi/agent/memories.json` (global, applies to all projects)
- `<cwd>/.pi/memories.json` (project-local, applies only to this project)

## Commands

- `/remember <text>` — save to global memory (default)
- `/remember -p <text>` — save to project memory
- `/memories` — list all memories (both scopes)
- `/forget <id>` — remove a memory by ID

## Tools (model-callable)

- `remember` — save a memory to persistent context (with scope parameter: "global" or "project")

## Installation

```bash
# From a local checkout
pi install npm:pi-memory

# Or symlink into ~/.pi/agent/extensions/
ln -s /path/to/pi-memory ~/.pi/agent/extensions/pi-memory
```
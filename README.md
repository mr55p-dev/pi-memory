# pi-memory

Pi extension: persistent global + per-project memory with **embedding-based
semantic retrieval**.

## What it does

- Stores memories in JSON files (global or project-local), each with its
  embedding vector and the model that produced it.
- On every user prompt, embeds the prompt and injects only the memories that
  are semantically relevant (via cosine similarity), under a token budget.
- **The model can save memories itself** via the `remember` tool (with scope
  parameter), and users can save them via `/remember`.
- Each memory is injected **at most once per chat**: the ids of memories
  already present in a session's context are tracked, so later turns of the
  same chat are not re-injected with them. A fresh chat starts with an empty
  record.
- If the embedding server is unreachable, or nothing clears the relevance bar,
  no memories are injected (there is no "inject all" fallback).

## How retrieval works

1. **On save** — the memory text is embedded via the configured
   OpenAI-compatible `/v1/embeddings` endpoint; the vector and model id are
   stored in the entry.
2. **On each prompt** — the prompt is embedded, and every stored memory is
   scored by cosine similarity.
3. A relevance bar keeps the signal high: a memory must clear either an
   absolute floor (`0.5`) or `0.65` of the best match's similarity, whichever
   is higher. At most `12` memories are injected, within a `2500`-token budget.
4. Selected memories are de-duplicated per chat: ids already injected into the
   session's context are skipped, so the same memory is never injected into
   the same chat twice. A fresh chat starts with an empty record.
5. Only the selected memories are injected, as a **separate hidden message**
   that follows the user prompt — the user message stays exactly as typed,
   the system prompt stays stable, and the prefix cache is preserved.
6. Entries without a usable embedding (e.g. saved while the server was down)
   are re-indexed in the background on the next session start, and are treated
   as unranked filler until then.

## Config

Memories are stored in:
- `~/.pi/agent/memories.json` (global, applies to all projects)
- `<cwd>/.pi/memories.json` (project-local, applies only to this project)

The embedding endpoint and model are configurable via environment variables:
- `PI_MEMORY_EMBED_BASE_URL` — OpenAI-compatible embeddings base URL
  (default: `http://mac-llm:1234/v1`)
- `PI_MEMORY_EMBED_MODEL` — embedding model id (default:
  `text-embedding-nomic-embed-text-v1.5`)

Tuning constants live at the top of `index.ts` (`MEMORY_TOKEN_BUDGET`,
`MAX_MEMORIES_INJECTED`, `MIN_SIMILARITY`, `RELATIVE_FLOOR`).

## Commands

- `/remember <text>` — save to global memory (default)
- `/remember -p <text>` — save to project memory
- `/memories` — list all memories (both scopes)
- `/forget <id>` — remove a memory by ID

## Tools (model-callable)

- `remember` — save a memory to persistent context (with scope parameter:
  "global" or "project")

## HTTP API (pi-web server plugin)

Alongside the extension, this package ships a **pi-web server plugin**
(`server-plugin.js`) that exposes the memory store over the pi-web
plugin-backend routes, so external clients (e.g. the PiOS iOS app) can
list, read, add, remove, and semantic-search memories without going through
a chat turn.

### Transports

The pi-web host routes operations to the plugin over three transports:

| Transport | Route | Notes |
|---|---|---|
| POST (request) | `/paired-plugin-backends/pi-memory/:operation` | all operations |
| GET (resource) | `/paired-plugin-backends/pi-memory/resources/:operation` | read-only operations only (`list`, `get`, `search`, `status`) |
| WS (channel) | `/paired-plugin-backends/pi-memory/channels/:operation` | all operations |

Every request carries the operation's input as JSON, plus the module
`revision` that pairs the call with the installed server module:

- POST body: `{ "revision": "<module revision>", "input": { ...input... } }`
- GET query: `?revision=<module revision>&input=<url-encoded JSON>` (input
  is capped at 4 KiB)
- WS: the first frame must be the open envelope
  `{ "version": 1, "kind": "open", "revision": "...", "input": {...} }`;
  every later frame is one operation input and gets one result frame in
  reply.

Mutating operations (`add`, `remove`, `reindex`) are rejected on the GET
transport with `405` — they require POST or a channel.

### Operations

- `list` — `{scope?: "global"|"project"|"all", cwd?}` → `{count, entries}`.
  `cwd` selects the project store; without it, only the global store is
  readable.
- `get` — `{id, cwd?}` → `{entry}` (searches both stores)
- `add` — `{text, category?, scope?, cwd?}` → `{entry, warning?}`. `scope`
  defaults to `"global"`; `"project"` requires `cwd`. Returns an error when
  an identical text already exists.
- `remove` — `{id, cwd?}` → `{removed: true}`
- `search` — `{query, scope?, cwd?, limit?}` → `{query, results, fallback}`.
  Results carry their `similarity` score; entries without a usable embedding
  are returned after the ranked ones (flagged via `fallback`) so a real
  memory is never silently dropped.
- `status` — `{}` → embedding configuration and per-store counts
- `reindex` — `{}` → re-embed entries that lack a usable vector (e.g. saved
  while the embedding server was down)

Every response is a plain JSON object; a rejected input comes back as
`{ "ok": false, "error": "..." }` rather than a transport-level failure.

### Example

```bash
# List every memory (global + project), via the gateway on the local machine
curl -s -X POST 'http://localhost:8504/api/paired-plugin-backends/pi-memory/list' \
  -H 'Content-Type: application/json' \
  -d '{"revision":"dev","input":{"scope":"all"}}'

# Semantic search, project store included
curl -s -X POST 'http://localhost:8504/api/paired-plugin-backends/pi-memory/search' \
  -H 'Content-Type: application/json' \
  -d '{"revision":"dev","input":{"query":"deploy preferences","cwd":"/Users/me/project","limit":5}}'
```

The plugin reads the store fresh on every operation and writes with atomic
tmp+rename updates, so it shares the files with the extension safely: as
with two editors on the same file, last writer wins. The extension reloads
the store at session start, so changes made through the API take effect in
agents on their next session (or `/reload`).

## Installation

```bash
# From a local checkout
pi install npm:pi-memory

# Or symlink into ~/.pi/agent/extensions/
ln -s /path/to/pi-memory ~/.pi/agent/extensions/pi-memory
```

The server plugin is declared in `package.json` under `piWeb.plugins`
(machine-specific, enabled by default), but the gateway only loads it when the
package is registered with its plugin catalog. Register the package directory in
the `packages` list of `~/.pi/agent/settings.json`:

```json
{
  "packages": [
    "/path/to/pi-memory"
  ]
}
```

Alternatively, symlink the package directory into `~/.pi-web/plugins/`. Either
way, restart the pi-web server so the catalog re-discovers it.

No browser entry is needed: the API is consumed over the plugin-backend
routes above, not through the pi-web UI.
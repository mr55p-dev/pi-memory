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

## Installation

```bash
# From a local checkout
pi install npm:pi-memory

# Or symlink into ~/.pi/agent/extensions/
ln -s /path/to/pi-memory ~/.pi/agent/extensions/pi-memory
```
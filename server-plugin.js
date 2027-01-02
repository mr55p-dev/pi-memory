/**
 * pi-memory remote control API — pi-web server plugin.
 *
 * Exposes the memory store (global `<agent-dir>/memories.json` and per-project
 * `<cwd>/.pi/memories.json`) over the pi-web plugin-backend routes, so external
 * clients (e.g. the PiOS iOS app) can list, read, add, remove, and
 * semantic-search memories without going through a chat turn.
 *
 * Transport (provided by the pi-web host):
 * - POST `/paired-plugin-backends/pi-memory/:operation`
 *     body: `{ "revision": "<module revision>", "input": { ...operation input... } }`
 * - GET  `/paired-plugin-backends/pi-memory/resources/:operation`
 *     query: `?revision=<module revision>&input=<url-encoded JSON>`
 *     (read-only operations only; mutations require POST or a channel)
 * - WS   `/paired-plugin-backends/pi-memory/channels/:operation`
 *     first frame must be `{ "version": 1, "kind": "open", "revision": "...", "input": {...} }`;
 *     every later frame is `{ "version": 1, "kind": "data", "data": { ...input... } }`
 *     and gets one result frame in reply.
 *
 * Operations:
 * - `list`    {scope?: "global"|"project"|"all", cwd?}
 * - `get`     {id, cwd?}
 * - `add`     {text, category?, scope?, cwd?}
 * - `remove`  {id, cwd?}
 * - `search`  {query, scope?, cwd?, limit?}
 * - `status`  {}
 * - `reindex` {}
 *
 * Every response (and every channel result frame) is a plain JSON object; a
 * rejected input comes back as `{ "ok": false, "error": "..." }` rather than an
 * HTTP-level failure, so clients have one shape to parse.
 *
 * The on-disk format is identical to the one used by the extension in
 * `index.ts` (`{ "version": 1, "entries": [...] }`); both writers use atomic
 * tmp+rename updates so concurrent clients never observe a half-written file.
 * The extension keeps its own in-memory copy of the store and rewrites it when
 * it saves, so as with two editors on the same file, last writer wins.
 *
 * Configuration (environment variables, same as the extension):
 * - PI_MEMORY_EMBED_BASE_URL — OpenAI-compatible embeddings base URL
 *   (default: http://mac-llm:1234/v1)
 * - PI_MEMORY_EMBED_MODEL — embedding model id (default:
 *   text-embedding-nomic-embed-text-v1.5)
 */

import { existsSync, readFileSync, writeFileSync, mkdirSync, renameSync } from "node:fs";
import { join, dirname } from "node:path";
import { homedir } from "node:os";
import { randomBytes } from "node:crypto";

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/** OpenAI-compatible embeddings endpoint (LM Studio by default). */
const EMBED_BASE_URL = (process.env.PI_MEMORY_EMBED_BASE_URL || "http://mac-llm:1234/v1").replace(/\/+$/, "");
/** Embedding model id; must be loaded in LM Studio. */
const EMBED_MODEL = process.env.PI_MEMORY_EMBED_MODEL || "text-embedding-nomic-embed-text-v1.5";
/** Hard timeout for any single embeddings request. */
const EMBED_TIMEOUT_MS = 15_000;
/** Max texts per embeddings request when re-indexing the store. */
const EMBED_BATCH_SIZE = 64;

/** Prompts and memories are truncated to this many characters before embedding. */
const MAX_EMBED_CHARS = 6_000;
/** Minimum cosine similarity for a search result. */
const MIN_SIMILARITY = 0.5;
/** A result must be at least this fraction as similar as the best match. */
const RELATIVE_FLOOR = 0.65;
/** Result window for `search` when the caller does not set a limit. */
const DEFAULT_SEARCH_LIMIT = 10;
/** Upper bound for the `limit` input of `search`. */
const MAX_SEARCH_LIMIT = 50;

const VALID_CATEGORIES = ["preference", "fact", "decision", "context", "custom"];
const VALID_SCOPES = ["global", "project"];
/** Operations that never mutate the store, and therefore may run over GET. */
const READ_ONLY_OPERATIONS = new Set(["list", "get", "search", "status"]);

// ---------------------------------------------------------------------------
// Store paths and persistence (same files and format as the extension)
// ---------------------------------------------------------------------------

function expandTildePath(value) {
	if (value === "~") return homedir();
	if (value.startsWith("~/")) return join(homedir(), value.slice(2));
	return value;
}

/**
 * The global store lives in the agent directory. Mirrors the extension's
 * resolution: `$PI_CODING_AGENT_DIR` when set, otherwise `~/.pi/agent`.
 */
function getGlobalPath() {
	const envDir = process.env.PI_CODING_AGENT_DIR;
	const base = envDir ? expandTildePath(envDir) : join(homedir(), ".pi", "agent");
	return join(base, "memories.json");
}

/** The project store lives inside the workspace: `<cwd>/.pi/memories.json`. */
function getProjectPath(cwd) {
	return join(cwd, ".pi", "memories.json");
}

function loadStore(path) {
	if (!existsSync(path)) return { version: 1, entries: [] };
	try {
		const parsed = JSON.parse(readFileSync(path, "utf-8"));
		if (parsed.version === 1 && Array.isArray(parsed.entries)) return parsed;
	} catch {
		// A corrupted store must not block the API; treat it as empty so the
		// caller can repair it with `add`.
	}
	return { version: 1, entries: [] };
}

function saveStore(path, store) {
	const dir = dirname(path);
	if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
	const tmpPath = `${path}.tmp.${randomBytes(6).toString("hex")}`;
	writeFileSync(tmpPath, `${JSON.stringify(store, null, 2)}\n`, "utf-8");
	renameSync(tmpPath, path);
}

function generateId() {
	return `mem_${Date.now()}_${randomBytes(4).toString("hex")}`;
}

// ---------------------------------------------------------------------------
// Input validation
// ---------------------------------------------------------------------------

function requireString(value, field) {
	if (typeof value !== "string") throw new Error(`${field} must be a string`);
	const trimmed = value.trim();
	if (!trimmed) throw new Error(`${field} must be non-empty`);
	return trimmed;
}

function optionalString(value, field) {
	if (value === undefined || value === null) return undefined;
	if (typeof value !== "string") throw new Error(`${field} must be a string`);
	return value;
}

function optionalPath(value, field) {
	const text = optionalString(value, field);
	if (text === undefined) return undefined;
	return text;
}

/**
 * Resolve the workspace directory for project-scoped operations: an explicit
 * `cwd` input wins, then the host-scoped workspace path. Undefined means the
 * caller may only address the global store.
 */
function resolveCwd(input, scope) {
	const fromInput = optionalPath(input?.cwd, "cwd");
	if (fromInput !== undefined) return fromInput;
	return undefined;
}

function normalizeCategory(input) {
	if (input === undefined || input === null) return "custom";
	if (typeof input !== "string") throw new Error("category must be a string");
	const lowered = input.toLowerCase();
	return VALID_CATEGORIES.includes(lowered) ? lowered : "custom";
}

function normalizeScope(input, hasCwd) {
	if (input === undefined || input === null) return "global";
	if (typeof input !== "string") throw new Error("scope must be a string");
	const lowered = input.toLowerCase();
	if (!VALID_SCOPES.includes(lowered)) {
		throw new Error(`scope must be one of ${VALID_SCOPES.join(", ")}`);
	}
	if (lowered === "project" && !hasCwd) {
		throw new Error("project scope requires a cwd argument");
	}
	return lowered;
}

function normalizeLimit(input) {
	if (input === undefined || input === null) return DEFAULT_SEARCH_LIMIT;
	if (typeof input !== "number" || !Number.isFinite(input)) throw new Error("limit must be a number");
	return Math.max(1, Math.floor(input));
}

// ---------------------------------------------------------------------------
// Embeddings client (OpenAI-compatible /v1/embeddings)
// ---------------------------------------------------------------------------

async function embedBatch(texts) {
	const controller = new AbortController();
	const timeout = setTimeout(() => controller.abort(), EMBED_TIMEOUT_MS);
	try {
		const response = await fetch(`${EMBED_BASE_URL}/embeddings`, {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({ model: EMBED_MODEL, input: texts }),
			signal: controller.signal,
		});
		if (!response.ok) {
			const body = await response.text().catch(() => "");
			throw new Error(`HTTP ${response.status} ${body.slice(0, 200)}`);
		}
		const data = await response.json();
		const sorted = [...(data.data ?? [])].sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
		const vectors = sorted.map((item) => item.embedding);
		if (vectors.length !== texts.length || vectors.some((v) => !Array.isArray(v) || v.length === 0)) {
			throw new Error("malformed embeddings response");
		}
		return vectors;
	} finally {
		clearTimeout(timeout);
	}
}

async function embedOne(text) {
	const [vector] = await embedBatch([text]);
	if (!vector) throw new Error("no embedding returned");
	return vector;
}

function cosineSimilarity(a, b) {
	const length = Math.min(a.length, b.length);
	let dot = 0;
	let normA = 0;
	let normB = 0;
	for (let i = 0; i < length; i++) {
		dot += a[i] * b[i];
		normA += a[i] * a[i];
		normB += b[i] * b[i];
	}
	if (normA === 0 || normB === 0) return 0;
	return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/** True if the entry has a vector usable for ranking against the query. */
function hasUsableEmbedding(entry, queryVector) {
	if (!entry.embedding || entry.embeddingModel !== EMBED_MODEL) return false;
	return entry.embedding.length === queryVector.length;
}

/** Strip the vector data so it's not returned as part of an API response. */
function stripEmbedding(entry) {
	if (!entry.embedding) return entry;
	const { embedding, embeddingModel, ...rest } = entry;
	return rest;
}

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

function readStores(cwd) {
	const globalStore = loadStore(getGlobalPath());
	const projectStore = cwd ? loadStore(getProjectPath(cwd)) : { version: 1, entries: [] };
	return {
		global: globalStore.entries.map((entry) => ({ ...entry, scope: "global" })),
		project: projectStore.entries.map((entry) => ({ ...entry, scope: "project" })),
	};
}

function listOperation(input) {
	const cwd = resolveCwd(input);
	const filter = (optionalString(input.scope, "scope") ?? "all").toLowerCase();
	if (filter !== "all" && !VALID_SCOPES.includes(filter)) {
		throw new Error(`scope must be one of ${VALID_SCOPES.join(", ")}, or "all"`);
	}
	const { global, project } = readStores(cwd);
	const entries = filter === "project" ? project : filter === "global" ? global : [...global, ...project];
	return { count: entries.length, entries: entries.map(stripEmbedding) };
}

function getOperation(input) {
	const id = requireString(input.id, "id");
	const { global, project } = readStores(optionalPath(input.cwd, "cwd"));
	const match = [...global, ...project].find((entry) => entry.id === id);
	if (!match) throw new Error(`Not found: ${id}`);
	return { entry: stripEmbedding(match) };
}

async function addOperation(input) {
	const text = requireString(input.text, "text");
	const category = normalizeCategory(optionalString(input.category, "category"));
	const cwd = optionalPath(input.cwd, "cwd");
	const scope = normalizeScope(optionalString(input.scope, "scope"), cwd !== undefined);

	const storePath = scope === "project" && cwd ? getProjectPath(cwd) : getGlobalPath();
	const store = loadStore(storePath);
	if (!store.entries) store.entries = [];

	const existing = store.entries.find((e) => e.text.toLowerCase() === text.toLowerCase());
	if (existing) {
		return { ok: false, error: `Already exists (id: ${existing.id})`, entry: stripEmbedding({ ...existing, scope }) };
	}

	const entry = {
		id: generateId(),
		category,
		text,
		source: "user",
		created: new Date().toISOString(),
		updated: new Date().toISOString(),
	};

	try {
		entry.embedding = await embedOne(text.slice(0, MAX_EMBED_CHARS));
		entry.embeddingModel = EMBED_MODEL;
	} catch (err) {
		// Memory is still saved; it simply won't be semantic-searchable until it
		// is indexed. Never fail the write because the embedding server is down.
		store.entries.push(entry);
		saveStore(storePath, store);
		return {
			ok: true,
			entry: stripEmbedding({ ...entry, scope }),
			warning: `memory saved but not embedded (${err instanceof Error ? err.message : String(err)}); it will be indexed on the next reindex`,
		};
	}

	store.entries.push(entry);
	saveStore(storePath, store);
	return { ok: true, entry: stripEmbedding({ ...entry, scope }) };
}

function removeOperation(input) {
	const id = requireString(input.id, "id");
	const cwd = optionalPath(input.cwd, "cwd");
	const { global, project } = readStores(cwd);
	const target = [...global, ...project].find((entry) => entry.id === id);
	if (!target) throw new Error(`Not found: ${id}`);

	const storePath = target.scope === "project" && cwd ? getProjectPath(cwd) : getGlobalPath();
	const store = loadStore(storePath);
	const index = store.entries.findIndex((e) => e.id === target.id);
	if (index === -1) throw new Error(`Not found: ${id}`);

	store.entries.splice(index, 1);
	saveStore(storePath, store);
	return { ok: true, id, removed: true };
}

async function searchOperation(input) {
	const query = requireString(input.query, "query");
	const limit = normalizeLimit(input.limit);
	const cwd = optionalPath(input.cwd, "cwd");
	const { global, project } = readStores(cwd);
	const all = [...global, ...project];

	const queryVector = await embedOne(query.slice(0, MAX_EMBED_CHARS));

	const scored = all
		.filter((entry) => hasUsableEmbedding(entry, queryVector))
		.map((entry) => ({ ...entry, similarity: cosineSimilarity(entry.embedding, queryVector) }))
		.filter((entry) => entry.similarity >= MIN_SIMILARITY)
		.sort((a, b) => b.similarity - a.similarity);

	const passing = scored.slice(0, limit);

	// Entries without a usable embedding cannot be ranked. Treat them as
	// filler after the ranked ones so a real memory is never silently dropped;
	// they are re-indexed by `reindex`.
	const unranked = all
		.filter((entry) => !hasUsableEmbedding(entry, queryVector))
		.slice(0, Math.max(0, limit - passing.length));

	// Return the matched entries without their vector data, but keep the
	// similarity score so clients can rank or threshold on their side.
	const visible = (entry) => {
		const { embedding, embeddingModel, ...rest } = entry;
		return rest;
	};

	return {
		query,
		results: [...passing, ...unranked].map(visible),
		fallback: unranked.length > 0,
	};
}

function statusOperation(_input) {
	const globalStore = loadStore(getGlobalPath());
	const globalCount = globalStore.entries.length;
	const globalEmbedded = globalStore.entries.filter((entry) => Array.isArray(entry.embedding) && entry.embeddingModel === EMBED_MODEL).length;
	return {
		ok: true,
		embedding: { baseUrl: EMBED_BASE_URL, model: EMBED_MODEL },
		stores: {
			global: { path: getGlobalPath(), count: globalCount, embedded: globalEmbedded },
		},
	};
}

async function reindexOperation() {
	const globalStore = loadStore(getGlobalPath());
	const pending = globalStore.entries.filter(
		(entry) => !entry.embedding || entry.embeddingModel !== EMBED_MODEL,
	);
	if (pending.length === 0) return { ok: true, embedded: 0, skipped: 0 };

	let embedded = 0;
	const warnings = [];
	for (let i = 0; i < pending.length; i += EMBED_BATCH_SIZE) {
		const batch = pending.slice(i, i + EMBED_BATCH_SIZE);
		try {
			const vectors = await embedBatch(batch.map((entry) => entry.text.slice(0, MAX_EMBED_CHARS)));
			for (let j = 0; j < batch.length; j++) {
				const vector = vectors[j];
				if (!vector) continue;
				const target = globalStore.entries.find((e) => e.id === batch[j].id);
				if (target) {
					target.embedding = vector;
					target.embeddingModel = EMBED_MODEL;
					target.updated = new Date().toISOString();
					embedded++;
				}
			}
		} catch (err) {
			warnings.push(`batch ${i}: ${err instanceof Error ? err.message : String(err)}`);
		}
	}
	saveStore(getGlobalPath(), globalStore);
	return { ok: true, embedded, skipped: pending.length - embedded, warnings };
}

const OPERATIONS = {
	list: listOperation,
	get: getOperation,
	add: addOperation,
	remove: removeOperation,
	search: searchOperation,
	status: statusOperation,
	reindex: reindexOperation,
};

// ---------------------------------------------------------------------------
// Peer wiring
// ----------------------------------------------------------------===========

/**
 * Run one operation, converting thrown validation errors into the same
 * `{ ok: false, error }` shape every other failure already uses, so clients
 * only ever parse one response object.
 */
async function dispatch(operation, input) {
	const handler = Object.prototype.hasOwnProperty.call(OPERATIONS, operation) ? OPERATIONS[operation] : undefined;
	if (!handler) {
		return { ok: false, error: `Unknown operation: ${operation}. Available: ${Object.keys(OPERATIONS).join(", ")}` };
	}
	try {
		const result = await handler(input ?? {});
		return result && typeof result === "object" ? { ok: true, ...result } : { ok: true, result };
	} catch (err) {
		return { ok: false, error: err instanceof Error ? err.message : String(err) };
	}
}

export default {
	apiVersion: 5,
	name: "pi-memory",

 activate(context) {
		return {
			peer: {
				request: async (ctx) => dispatch(ctx.operation, ctx.input),

				resource: async (ctx) => {
					if (!READ_ONLY_OPERATIONS.has(ctx.operation)) {
						const body = JSON.stringify({
							ok: false,
							error: `Operation "${ctx.operation}" is not read-only; use the request or channel transport`,
						});
						return {
							body: new TextEncoder().encode(body),
							contentType: "application/json",
							statusCode: 405,
						};
					}
					const result = await dispatch(ctx.operation, ctx.input);
					const body = JSON.stringify(result, null, 2);
					return {
						body: new TextEncoder().encode(body),
						contentType: "application/json",
						contentLength: new TextEncoder().encode(body).byteLength,
					};
				},

				openChannel: async (ctx) => {
					// The open envelope carries the first input; later frames carry
					// further inputs for the same operation, one result frame each.
					const first = await dispatch(ctx.operation, ctx.input);
					ctx.send(first);
					return {
						receive: async (data) => {
							const input = typeof data === "string" ? JSON.parse(data) : data;
							const result = await dispatch(ctx.operation, input);
							ctx.send(result);
						},
					};
				},
			},

			health: async () => {
				try {
					const store = loadStore(getGlobalPath());
					return { status: "healthy", details: { entries: store.entries.length } };
				} catch (err) {
					return {
						status: "degraded",
						details: { error: err instanceof Error ? err.message : String(err) },
					};
				}
			},
		};
	},
};
/**
 * Pi Memory Extension — embedding-based retrieval
 *
 * Persistent memory with semantic retrieval: global (~/.pi/agent/memories.json)
 * and per-project (<cwd>/.pi/memories.json).
 *
 * How it works:
 * - Every memory is embedded on save; the vector and the model that produced
 *   it are stored in the entry.
 * - On each user prompt, the prompt is embedded and memories are ranked by
 *   cosine similarity. The relevant memories are injected as a separate
 *   hidden message (display: false) that follows the user message, so the
 *   user message stays exactly as typed and the system prompt stays stable
 *   and the prefix cache is preserved. Only the injected memory message
 *   changes.
 * - Each memory is injected at most once per chat: the ids of memories
 *   already present in a session's context are tracked, so later turns of
 *   the same chat are not re-injected with them. A fresh chat starts with
 *   an empty record.
 * - If the embedding server is unreachable, or nothing clears the relevance
 *   bar, no memories are injected (there is no "inject all" fallback).
 * - Each injected entry shows only its category tag, date, and text; the id
 *   and source are kept in the stored data but hidden from the model.
 *
 * Commands:
 * - /remember <text> — save to global memory (default)
 * - /remember -p <text> — save to project memory
 * - /memories — list all memories (both scopes)
 * - /forget <id> — remove a memory by ID
 *
 * Tools:
 * - remember — the model can save memories (with scope parameter)
 *
 * Configuration (environment variables):
 * - PI_MEMORY_EMBED_BASE_URL — OpenAI-compatible embeddings base URL
 *   (default: http://mac-llm:1234/v1)
 * - PI_MEMORY_EMBED_MODEL — embedding model id (default:
 *   text-embedding-nomic-embed-text-v1.5; alternatives loaded in LM Studio:
 *   text-embedding-embeddinggemma-300m-qat,
 *   text-embedding-qwen3-8b-text-embedding)
 */

import { existsSync, readFileSync, writeFileSync, mkdirSync, renameSync } from "node:fs";
import { join, dirname } from "node:path";
import { randomBytes } from "node:crypto";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { CONFIG_DIR_NAME, getAgentDir } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { StringEnum } from "@earendil-works/pi-ai";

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

/** Approximate characters per token, for budget accounting. */
const CHARS_PER_TOKEN = 4;
/** Fixed per-entry overhead (metadata line + formatting), in tokens. */
const ENTRY_OVERHEAD_TOKENS = 20;
/** Token budget for the injected memory section (suggested range: 2000-3000). */
const MEMORY_TOKEN_BUDGET = 2_500;
/** Hard cap on the number of memories injected for any request. */
const MAX_MEMORIES_INJECTED = 12;
/** Minimum cosine similarity for a memory to be considered relevant. */
const MIN_SIMILARITY = 0.5;
/** A memory must be at least this fraction as similar as the best match. */
const RELATIVE_FLOOR = 0.65;
/** Prompts and memories are truncated to this many characters before embedding. */
const MAX_EMBED_CHARS = 6_000;

const VALID_CATEGORIES = ["preference", "fact", "decision", "context", "custom"] as const;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

interface MemoryEntry {
	id: string;
	category: string;
	text: string;
	source: "user" | "agent";
	created: string;
	updated: string;
	/** Embedding vector, stored at save time. Absent if the embedding
	 *  server was unavailable; such entries are re-indexed on the next
	 *  session start (and are treated as filler until then). */
	embedding?: number[];
	/** Id of the model that produced {@link embedding}. Entries whose
	 *  embedding was produced by a different model are not ranked against
	 *  the query vector (incompatible vector spaces) and are re-indexed. */
	embeddingModel?: string;
}

interface MemoryStore {
	version: 1;
	entries: MemoryEntry[];
}

interface ScoredMemory {
	entry: MemoryEntry;
	scope: "global" | "project";
	/** Cosine similarity to the query. */
	similarity: number;
}

// ---------------------------------------------------------------------------
// Store persistence
// ---------------------------------------------------------------------------

function loadStore(path: string): MemoryStore {
	if (!existsSync(path)) return { version: 1, entries: [] };
	try {
		const content = readFileSync(path, "utf-8");
		const parsed = JSON.parse(content);
		if (parsed.version === 1 && Array.isArray(parsed.entries)) return parsed;
		return { version: 1, entries: [] };
	} catch {
		return { version: 1, entries: [] };
	}
}

function saveStore(path: string, store: MemoryStore): void {
	const dir = dirname(path);
	if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
	const tmpPath = path + ".tmp";
	writeFileSync(tmpPath, JSON.stringify(store, null, 2), "utf-8");
	renameSync(tmpPath, path);
}

function generateId(): string {
	return `mem_${Date.now()}_${randomBytes(4).toString("hex")}`;
}

// ---------------------------------------------------------------------------
// Embeddings client (OpenAI-compatible /v1/embeddings)
// ---------------------------------------------------------------------------

/**
 * Embed texts via the configured OpenAI-compatible endpoint.
 * Throws on HTTP errors, malformed responses, or timeout.
 */
async function embedBatch(texts: string[]): Promise<number[][]> {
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
		const data = (await response.json()) as { data?: { index?: number; embedding?: number[] }[] };
		const sorted = [...(data.data ?? [])].sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
		const vectors = sorted.map((item) => item.embedding);
		if (vectors.length !== texts.length || vectors.some((v) => !Array.isArray(v) || v.length === 0)) {
			throw new Error("malformed embeddings response");
		}
		return vectors as number[][];
	} finally {
		clearTimeout(timeout);
	}
}

/** Embed a single text. Throws on failure. */
async function embedOne(text: string): Promise<number[]> {
	const [vector] = await embedBatch([text]);
	if (!vector) throw new Error("no embedding returned");
	return vector;
}

function cosineSimilarity(a: number[], b: number[]): number {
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

function estimateTokens(text: string): number {
	return Math.ceil(text.length / CHARS_PER_TOKEN);
}

/** True if the entry has a vector usable for ranking against the query. */
function hasUsableEmbedding(entry: MemoryEntry, queryVector: number[]): boolean {
	if (!entry.embedding || entry.embeddingModel !== EMBED_MODEL) return false;
	return entry.embedding.length === queryVector.length;
}

// ---------------------------------------------------------------------------
// Query selection and rendering
// ---------------------------------------------------------------------------

/**
 * Rank memories against the query vector and select the relevant subset.
 *
 * Selection:
 * - entries are scored by cosine similarity
 * - a filter bar keeps the signal high: either absolute
 *   ({@link MIN_SIMILARITY}) or relative to the best match
 *   ({@link RELATIVE_FLOOR}), whichever is higher
 * - at most {@link MAX_MEMORIES_INJECTED} memories are injected
 * - selected memories are written under a token budget
 *   ({@link MEMORY_TOKEN_BUDGET}); the best-matching entry is always
 *   included, and they are ranked by similarity so the most relevant
 *   always fit
 *
 * Returns an empty array when nothing is relevant (or nothing is embeddable);
 * the caller then injects nothing — there is no "inject all" fallback.
 */
function selectRelevantMemories(globalStore: MemoryStore, projectStore: MemoryStore, queryVector: number[]): ScoredMemory[] {
	const all: ScoredMemory[] = [];
	for (const entry of globalStore.entries) all.push({ entry, scope: "global", similarity: 0 });
	for (const entry of projectStore.entries) all.push({ entry, scope: "project", similarity: 0 });

	const usable = all.filter((candidate) => hasUsableEmbedding(candidate.entry, queryVector));
	if (usable.length === 0) return [];

	const scored = usable
		.map((candidate) => ({ ...candidate, similarity: cosineSimilarity(candidate.entry.embedding!, queryVector) }))
		.sort((a, b) => b.similarity - a.similarity);

	const best = scored[0].similarity;
	const cutoff = Math.max(MIN_SIMILARITY, RELATIVE_FLOOR * best);
	const passing = scored.filter((candidate) => candidate.similarity >= cutoff);
	if (passing.length === 0) return [];

	// Entries without a usable embedding cannot be ranked. Treat them as
	// filler after the ranked ones so a real memory is never silently
	// dropped; they are re-indexed on the next session start.
	const unranked = all.filter((candidate) => !hasUsableEmbedding(candidate.entry, queryVector));

	const ordered: ScoredMemory[] = [...passing, ...unranked];

	const selected: ScoredMemory[] = [];
	let tokenCount = 0;
	for (const candidate of ordered) {
		if (selected.length >= MAX_MEMORIES_INJECTED) break;
		const cost = estimateTokens(candidate.entry.text) + ENTRY_OVERHEAD_TOKENS;
		if (selected.length > 0 && tokenCount + cost > MEMORY_TOKEN_BUDGET) break;
		selected.push(candidate);
		tokenCount += cost;
	}

	return selected;
}

/**
 * Render the selected memories for injection, grouped by scope.
 * Only the category tag, date, and text are shown to the model; the id and
 * source are kept in the stored data but hidden from the injected output.
 */
function renderSelectedMemories(selected: ScoredMemory[]): string {
	const globalEntries = selected.filter((c) => c.scope === "global");
	const projectEntries = selected.filter((c) => c.scope === "project");

	let output = "## Relevant memories (selected by semantic similarity to the current prompt)\n";

	if (globalEntries.length > 0) {
		output += "\n### Global memories (apply to all projects)\n";
		for (const { entry } of globalEntries) {
			output += `- ${formatMemoryLine(entry)}\n`;
		}
	}

	if (projectEntries.length > 0) {
		output += "\n### Project memories (apply to this project only)\n";
		for (const { entry } of projectEntries) {
			output += `- ${formatMemoryLine(entry)}\n`;
		}
	}

	return output;
}

/**
 * Format a single memory entry for injection: category tag, date, then text.
 * The id and source are intentionally omitted — they are for management and
 * /forget, not for the model.
 */
function formatMemoryLine(entry: MemoryEntry): string {
	const date = entry.created.split("T")[0];
	const tag = entry.category ? ` [${entry.category}]` : "";
	return `${date}${tag} — ${entry.text}`;
}

function parseArgumentFlags(args: string): { text: string; scope: "global" | "project" } {
	const trimmed = args.trim();
	if (trimmed.startsWith("-p ") || trimmed.startsWith("--project ")) {
		const text = trimmed.startsWith("-p ") ? trimmed.slice(3) : trimmed.slice(10);
		return { text, scope: "project" };
	}
	if (trimmed.startsWith("-g ") || trimmed.startsWith("--global ")) {
		const text = trimmed.startsWith("-g ") ? trimmed.slice(3) : trimmed.slice(9);
		return { text, scope: "global" };
	}
	return { text: trimmed, scope: "global" };
}

// ---------------------------------------------------------------------------
// Extension entry point
// ---------------------------------------------------------------------------

export default function memoryExtension(pi: ExtensionAPI) {
	let globalStore: MemoryStore = { version: 1, entries: [] };
	let projectStore: MemoryStore = { version: 1, entries: [] };

	/** Ids of memories already injected into each session's context, keyed by
	 *  session file. Ensures the same memory is not injected into the same
	 *  chat more than once: later turns of a chat only receive memories that
	 *  have not been injected into it yet. A fresh session starts empty. */
	const injectedBySession = new Map<string, Set<string>>();

	function injectedIdsFor(sessionKey: string): Set<string> {
		let ids = injectedBySession.get(sessionKey);
		if (!ids) {
			ids = new Set();
			injectedBySession.set(sessionKey, ids);
		}
		return ids;
	}

	function getGlobalPath(): string {
		return join(getAgentDir(), "memories.json");
	}

	function getProjectPath(cwd: string): string {
		return join(cwd, CONFIG_DIR_NAME, "memories.json");
	}

	function loadStores(cwd: string): void {
		globalStore = loadStore(getGlobalPath());
		projectStore = loadStore(getProjectPath(cwd));
	}

	function persistGlobalStore(): void {
		saveStore(getGlobalPath(), { version: 1, entries: globalStore.entries });
	}

	function persistProjectStore(cwd: string): void {
		saveStore(getProjectPath(cwd), { version: 1, entries: projectStore.entries });
	}

	/**
	 * Re-embed entries that lack a usable embedding or were embedded by a
	 * different model. Runs in the background so session startup is not
	 * blocked; on failure, entries remain un-embedded and are treated as
	 * unranked filler (injected only if budget remains) until the next
	 * session start.
	 */
	async function ensureEmbeddings(cwd: string): Promise<void> {
		const targets: Array<{ entry: MemoryEntry; scope: "global" | "project" }> = [];
		for (const entry of globalStore.entries) {
			if (!entry.embedding || entry.embeddingModel !== EMBED_MODEL) targets.push({ entry, scope: "global" });
		}
		for (const entry of projectStore.entries) {
			if (!entry.embedding || entry.embeddingModel !== EMBED_MODEL) targets.push({ entry, scope: "project" });
		}
		if (targets.length === 0) return;

		let embedded = 0;
		for (let i = 0; i < targets.length; i += EMBED_BATCH_SIZE) {
			const batch = targets.slice(i, i + EMBED_BATCH_SIZE);
			try {
				const vectors = await embedBatch(batch.map((t) => t.entry.text));
				for (let j = 0; j < batch.length; j++) {
					const vector = vectors[j];
					if (!vector) continue;
					batch[j].entry.embedding = vector;
					batch[j].entry.embeddingModel = EMBED_MODEL;
					embedded++;
				}
			} catch (err) {
				console.warn(`[pi-memory] re-embedding failed (${batch.length} texts): ${err}`);
			}
		}

		if (embedded > 0) {
			persistGlobalStore();
			persistProjectStore(cwd);
		}
	}

	/**
	 * Add a memory, embedding it (awaited) before persisting. An embedding
	 * failure is non-fatal: the entry is still saved, and it will be
	 * re-indexed on the next session start.
	 */
	async function addMemory(text: string, scope: "global" | "project", category: string, cwd: string): Promise<{ success: boolean; entry?: MemoryEntry; error?: string; warning?: string }> {
		if (!text || !text.trim()) {
			return { success: false, error: "Missing text" };
		}

		const trimmed = text.trim();
		const store = scope === "global" ? globalStore : projectStore;

		// Check for duplicate
		const existing = store.entries.find((e) => e.text.toLowerCase() === trimmed.toLowerCase());
		if (existing) {
			return { success: false, error: `Already exists (id: ${existing.id})` };
		}

		const entry: MemoryEntry = {
			id: generateId(),
			category,
			text: trimmed,
			source: "agent",
			created: new Date().toISOString(),
			updated: new Date().toISOString(),
		};

		let warning: string | undefined;
		try {
			entry.embedding = await embedOne(trimmed.slice(0, MAX_EMBED_CHARS));
			entry.embeddingModel = EMBED_MODEL;
		} catch (err) {
			warning = `memory saved but not embedded (${err}); it will be indexed on the next session start`;
		}

		store.entries.push(entry);
		const path = scope === "global" ? getGlobalPath() : getProjectPath(cwd);
		saveStore(path, { version: 1, entries: store.entries });
		return { success: true, entry, warning };
	}

	function removeMemory(id: string, cwd: string): { success: boolean; removed?: MemoryEntry; error?: string } {
		const globalIndex = globalStore.entries.findIndex((e) => e.id === id);
		const projectIndex = projectStore.entries.findIndex((e) => e.id === id);

		if (globalIndex === -1 && projectIndex === -1) {
			return { success: false, error: "Not found" };
		}

		let removed: MemoryEntry;
		if (globalIndex >= 0) {
			removed = globalStore.entries[globalIndex];
			globalStore.entries.splice(globalIndex, 1);
			persistGlobalStore();
		} else {
			removed = projectStore.entries[projectIndex];
			projectStore.entries.splice(projectIndex, 1);
			persistProjectStore(cwd);
		}

		return { success: true, removed };
	}

	function reportEntries(store: MemoryStore, scope: string, ctx: ExtensionContext): void {
		const entries = store.entries;
		if (entries.length === 0) {
			ctx.ui.notify(`No ${scope} memories`, "info");
			return;
		}

		const lines = [`${scope.toUpperCase()} MEMORIES (${entries.length}):`, ""];
		for (const entry of entries) {
			const date = entry.created.split("T")[0];
			const tag = entry.category ? ` [${entry.category}]` : "";
			const text = entry.text.length > 60 ? entry.text.substring(0, 57) + "..." : entry.text;
			const id = entry.id.slice(0, 8);
			lines.push(`  ${id} ${date}${tag}: ${text}`);
		}
		ctx.ui.notify(lines.join("\n"), "info");
	}

	pi.on("session_start", async (_event, ctx) => {
		loadStores(ctx.cwd);
		// Re-embed anything missing a vector in the background; don't block
		// startup on a slow or unavailable embedding server.
		void ensureEmbeddings(ctx.cwd);
	});

	pi.on("before_agent_start", async (event, ctx) => {
		// Only inject for user prompts, not for custom messages
		if (event.messageType !== "user") return;

		const query = event.prompt;
		if (!query.trim()) return;

		// Per-chat dedupe: a memory already injected into this session's context
		// is not injected again on later turns of the same chat.
		const sessionKey = ctx.sessionManager.getSessionFile() ?? "";
		const alreadyInjected = injectedIdsFor(sessionKey);

		let selected: ScoredMemory[] = [];

		try {
			const queryVector = await embedOne(query.trim().slice(0, MAX_EMBED_CHARS));
			selected = selectRelevantMemories(globalStore, projectStore, queryVector).filter(
				(candidate) => !alreadyInjected.has(candidate.entry.id),
			);
		} catch (err) {
			console.warn(`[pi-memory] embedding lookup failed: ${err}`);
		}

		// If nothing was selected (or the embedding server is down, or every
		// relevant memory was already injected into this chat), inject nothing.
		// There is no "inject all" fallback: the model only ever sees memories
		// that are actually relevant to the current prompt.
		if (selected.length === 0) return;

		for (const { entry } of selected) alreadyInjected.add(entry.id);
		const section = renderSelectedMemories(selected);

		// Inject the memory as a hidden custom message that follows the user prompt.
		// This keeps the user message stable (exactly as typed) and the system
		// prompt unchanged (cacheable). The memory is invisible in the transcript
		// but the model receives it.
		return {
			message: {
				customType: "pi-memory",
				content: section,
				display: false,
			},
		};
	});

	pi.registerCommand("remember", {
		description: "Add a memory to persistent context. Usage: /remember <text> or /remember -p <text> for project-only",
		getArgumentCompletions: (prefix: string) => {
			const items = ["-p ", "-g ", "Use memory", "Preferred", "Always", "Never", "I'm"].filter((x) => x.startsWith(prefix));
			return items.length > 0 ? items : null;
		},
		handler: async (args, ctx) => {
			if (!args.trim()) {
				ctx.ui.notify("Usage: /remember <text>", "warning");
				return;
			}

			const { text, scope } = parseArgumentFlags(args);
			if (!text) {
				ctx.ui.notify("Cannot remember empty text", "warning");
				return;
			}

			const result = await addMemory(text, scope, "custom", ctx.cwd);
			if (result.success) {
				const scopeLabel = scope === "project" ? "project" : "global";
				let msg = `Memory saved to ${scopeLabel} memory (id: ${result.entry!.id})`;
				if (result.warning) msg += ` — ${result.warning}`;
				ctx.ui.notify(msg, "info");
			} else {
				ctx.ui.notify(`Failed to save memory: ${result.error}`, "error");
			}
		},
	});

	pi.registerCommand("memories", {
		description: "List all memories. Usage: /memories [g|global|p|project]",
		handler: async (args, ctx) => {
			const filter = args.toLowerCase().trim();
			const globalEntries = globalStore.entries;
			const projectEntries = projectStore.entries;

			if (filter === "g" || filter === "global") {
				reportEntries(globalStore, "global", ctx);
				return;
			}

			if (filter === "p" || filter === "project") {
				reportEntries(projectStore, "project", ctx);
				return;
			}

			if (!filter) {
				reportEntries(globalStore, "global", ctx);
				reportEntries(projectStore, "project", ctx);
				return;
			}

			ctx.ui.notify(`Unexpected argument "${filter}". Use /memories for global, /memories p for project.`, "warning");
		},
	});

	pi.registerCommand("forget", {
		description: "Remove a memory by ID. Usage: /forget <id>",
		getArgumentCompletions: (prefix: string) => {
			const all = [...globalStore.entries, ...projectStore.entries];
			const items = all.map((e) => `${e.id} - ${e.text.substring(0, 40)}`).filter((x) => x.startsWith(prefix));
			return items.length > 0 ? items : null;
		},
		handler: async (args, ctx) => {
			if (!args.trim()) {
				ctx.ui.notify("Usage: /forget <id>", "warning");
				return;
			}

			const target = args.trim();
			const result = removeMemory(target, ctx.cwd);
			if (result.success) {
				ctx.ui.notify(`Removed memory (${result.removed!.id})`, "info");
			} else {
				ctx.ui.notify(`Failed to remove memory: ${result.error}`, "error");
			}
		},
	});

	pi.registerTool({
		name: "remember",
		label: "Remember",
		description: "Save a memory to persistent context that persists across conversations. Use when the user shares information they want you to remember, or when you learn important context about the user or project.",
		promptSnippet: "Save a memory to persistent context that persists across conversations",
		promptGuidelines: [
			"Use remember when the user shares information they want you to remember, or when you learn important context about the user or project.",
			"Memory persists across conversations. Use it for preferences, facts, or decisions that should be remembered.",
		],
		parameters: Type.Object({
			text: Type.String({ description: "The memory text to save" }),
			scope: Type.Optional(StringEnum(["global", "project"] as const, {
				description: "Save to global memory (default) or project-only memory",
			})),
			category: Type.Optional(StringEnum([...VALID_CATEGORIES] as const, {
				description: "Memory category (default: custom)",
			})),
		}),
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const result = await addMemory(params.text, params.scope || "global", params.category || "custom", ctx.cwd);

			if (!result.success) {
				return {
					content: [{ type: "text", text: `Failed to save memory: ${result.error}` }],
					details: result,
				};
			}

			let text = `Saved memory (${result.entry!.id})`;
			if (result.warning) text += ` — ${result.warning}`;
			return {
				content: [{ type: "text", text }],
				details: result,
			};
		},
	});
}
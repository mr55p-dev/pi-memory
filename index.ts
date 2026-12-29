/**
 * Pi Memory Extension
 *
 * Persistent memory: global (~/.pi/agent/memories.json) and per-project (<cwd>/.pi/memories.json).
 * Memories are injected into the system prompt on every request.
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
 * Config files (merged, project takes precedence for reading):
 * - ~/.pi/agent/memories.json (global)
 * - <cwd>/.pi/memories.json (project-local)
 */

import { existsSync, readFileSync, writeFileSync, mkdirSync, renameSync } from "node:fs";
import { join, dirname } from "node:path";
import { randomBytes } from "node:crypto";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { CONFIG_DIR_NAME, getAgentDir } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { StringEnum } from "@earendil-works/pi-ai";

interface MemoryEntry {
	id: string;
	category: string;
	text: string;
	source: "user" | "agent";
	created: string;
	updated: string;
}

interface MemoryStore {
	version: 1;
	entries: MemoryEntry[];
}

const VALID_CATEGORIES = ["preference", "fact", "decision", "context", "custom"] as const;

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

function renderMemories(globalStore: MemoryStore, projectStore: MemoryStore, cwd: string): string {
	const globalEntries = globalStore.entries;
	const projectEntries = projectStore.entries;

	if (globalEntries.length === 0 && projectEntries.length === 0) {
		return "No memories yet. Use /remember to add memories, or the remember tool to save ones you learn.";
	}

	let output = "";

	if (globalEntries.length > 0) {
		output += "## Global memories (apply to all projects)\n";
		for (const entry of globalEntries) {
			const date = entry.created.split("T")[0];
			const tag = entry.category ? ` [${entry.category}]` : "";
			output += `- ${entry.text}${tag} (id: ${entry.id}, created: ${date}, source: ${entry.source})\n`;
		}
	}

	if (projectEntries.length > 0) {
		output += `\n## Project memories (apply to this project only)\n`;
		for (const entry of projectEntries) {
			const date = entry.created.split("T")[0];
			const tag = entry.category ? ` [${entry.category}]` : "";
			output += `- ${entry.text}${tag} (id: ${entry.id}, created: ${date}, source: ${entry.source})\n`;
		}
	}

	return output;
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

export default function memoryExtension(pi: ExtensionAPI) {
	let globalStore: MemoryStore = { version: 1, entries: [] };
	let projectStore: MemoryStore = { version: 1, entries: [] };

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

	function addMemory(text: string, scope: "global" | "project", category: string, cwd: string): { success: boolean; entry?: MemoryEntry; error?: string } {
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

		store.entries.push(entry);

		// Atomic write
		const path = scope === "global" ? getGlobalPath() : getProjectPath(cwd);
		saveStore(path, { version: 1, entries: store.entries });

		return { success: true, entry };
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
			saveStore(getGlobalPath(), { version: 1, entries: globalStore.entries });
		} else {
			removed = projectStore.entries[projectIndex];
			projectStore.entries.splice(projectIndex, 1);
			saveStore(getProjectPath(cwd), { version: 1, entries: projectStore.entries });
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
	});

	pi.on("before_agent_start", async (event, ctx) => {
		const memoryCoverage = renderMemories(globalStore, projectStore, ctx.cwd);
		return {
			systemPrompt: event.systemPrompt + "\n\n" + memoryCoverage,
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

			const result = addMemory(text, scope, "custom", ctx.cwd);
			if (result.success) {
				const scopeLabel = scope === "project" ? "project" : "global";
				ctx.ui.notify(`Memory saved to ${scopeLabel} memory (id: ${result.entry!.id})`, "info");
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
			const result = addMemory(params.text, params.scope || "global", params.category || "custom", ctx.cwd);

			if (!result.success) {
				return {
					content: [{ type: "text", text: `Failed to save memory: ${result.error}` }],
					details: result,
				};
			}

			return {
				content: [{ type: "text", text: `Saved memory (${result.entry!.id})` }],
				details: result,
			};
		},
	});
}
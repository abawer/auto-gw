// Headless free-pi provider registration, ported from dennisonbertram/free-pi-cli
// (MIT): the provider config in src/provider.ts and the /client-version catalog
// load in src/pi-launch.ts. The official CLI is TUI-only, so this extension
// registers the same provider (and only its free catalog models) with the headless
// pi CLI, which the gateway drives one request per process.
//
// Auth comes from the pi agent dir's credentials.json ({ token, issuer }); the
// catalog is fetched per process so pinned models stay current. Ads are opted
// out (x-ad-context: none) — the gateway has no ad consent.
import { readFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { join } from "node:path";

const DEFAULT_BASE_URL = "https://api.freepi.ai";
// Must match the installed free-pi-cli version (server minCliVersion gate).
const CLIENT_VERSION = process.env.FREEPI_CLIENT_VERSION || "0.6.35";
const MAX_OUTPUT_TOKENS = 32768;
const DEFAULT_CONTEXT_WINDOW = 262144;
const LONG_CONTEXT_WINDOW = 420000;
const FREE_ACCESS = new Set(["free_unlimited", "free"]);
const CONTEXT_WINDOWS = {
  particle: 420000,
  "deepseek-v4-flash": 420000,
  "deepseek-v4-pro": 420000,
  "glm-5.3-flash": 420000,
  "hy4-flash": 420000,
  "ling-3.1-flash": 420000,
  "solar-mini-4": 420000,
  fusion: 420000,
  "🧨 fusion": 420000,
  "gemini-4-hydrogen": 420000,
  "gemini-4-argon": 420000,
  "gemini-4-argon-flex": 420000,
  "ling-3.0-tiny": 262144,
  "ling-3.0-flash": 262144,
  "qwen3.5-35b-darkbloom": 262144,
  "gpt-oss-20b": 131072,
  "qwen3.7-flash": 185000,
  "gpt-6.2-astra": 195000,
  "savant-1.4": 3400000,
  "deepseek-v4.1-flash-1017-ultrafast": 200000,
  "deepseek-v4.1-flash-600tps": 200000,
  "abliterated-large-v2": 200000,
};

function contextWindowFor(modelId) {
  const id = modelId.slice(modelId.lastIndexOf("/") + 1);
  if (Object.hasOwn(CONTEXT_WINDOWS, id)) return CONTEXT_WINDOWS[id];
  if (
    id.startsWith("deepseek-v4.1-flash") ||
    id.startsWith("deepseek-v4-flash")
  ) {
    return LONG_CONTEXT_WINDOW;
  }
  return DEFAULT_CONTEXT_WINDOW;
}

function isFreeModel(model) {
  if (model.unavailable === true) return false;
  return model.free === true || FREE_ACCESS.has(model.access);
}

function buildModel(model) {
  return {
    id: model.id,
    name: model.name,
    reasoning: true,
    compat: { supportsDeveloperRole: false },
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: contextWindowFor(String(model.id)),
    maxTokens: MAX_OUTPUT_TOKENS,
  };
}

export default async function (pi) {
  const agentDir =
    process.env.PI_CODING_AGENT_DIR || process.env.FREEPI_AGENT_DIR;
  if (!agentDir) {
    console.error("freepi extension: PI_CODING_AGENT_DIR is not set");
    return;
  }
  let token;
  try {
    token = JSON.parse(readFileSync(join(agentDir, "credentials.json"), "utf8"))
      .token;
  } catch (error) {
    console.error(
      `freepi extension: unable to read credentials: ${
        error instanceof Error ? error.message : String(error)
      }`,
    );
    return;
  }
  if (typeof token !== "string" || token.length === 0) {
    console.error("freepi extension: credentials token is empty");
    return;
  }

  const baseUrl = (
    process.env.FREEPI_BASE_URL || DEFAULT_BASE_URL
  ).replace(/\/+$/, "");
  let catalog;
  try {
    const response = await fetch(new URL("/client-version", baseUrl), {
      headers: { authorization: `Bearer ${token}` },
      redirect: "error",
    });
    if (!response.ok) {
      throw new Error(`/client-version HTTP ${response.status}`);
    }
    catalog = await response.json();
  } catch (error) {
    console.error(
      `freepi extension: catalog fetch failed: ${
        error instanceof Error ? error.message : String(error)
      }`,
    );
    return;
  }

  const free = (Array.isArray(catalog.models) ? catalog.models : []).filter(
    (model) =>
      typeof model === "object" &&
      model !== null &&
      isFreeModel(model),
  );
  const main = free.filter((model) => model.section !== "defense");
  const defense = free.filter((model) => model.section === "defense");
  if (main.length === 0 && defense.length === 0) {
    console.error("freepi extension: catalog has no free models");
    return;
  }

  const headers = {
    "x-session-id": randomUUID(),
    "x-client-version": CLIENT_VERSION,
    "x-ad-context": "none",
  };
  const register = (name, models) => {
    if (models.length === 0) return;
    pi.registerProvider(name, {
      name,
      baseUrl: baseUrl.endsWith("/v1") ? baseUrl : `${baseUrl}/v1`,
      apiKey: token,
      api: "openai-completions",
      headers,
      models: models.map(buildModel),
    });
  };
  register("free-pi", main);
  register("free-pi-defense", defense);
}
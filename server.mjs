import { randomUUID, timingSafeEqual } from "node:crypto";
import { createServer } from "node:http";
import { readFileSync } from "node:fs";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { pathToFileURL } from "node:url";

const MAX_BODY_BYTES = 20 * 1024 * 1024;
const BLACKLIST_PATH = "/config/blacklist.json";
const RESPONSE_HEADERS = ["content-type", "cache-control", "retry-after", "x-request-id"];

function isAuthorized(request, apiKey) {
  const value = request.headers.authorization || "";
  const token = value.startsWith("Bearer ") ? value.slice(7) : "";
  const expected = Buffer.from(apiKey);
  const received = Buffer.from(token);
  return received.length === expected.length && timingSafeEqual(received, expected);
}

function sendJson(response, status, value) {
  response.writeHead(status, { "content-type": "application/json; charset=utf-8" });
  response.end(JSON.stringify(value));
}

async function readJson(request) {
  const chunks = [];
  let size = 0;
  for await (const chunk of request) {
    size += chunk.length;
    if (size > MAX_BODY_BYTES) throw Object.assign(new Error("Request too large"), { status: 413 });
    chunks.push(chunk);
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch {
    throw Object.assign(new Error("Invalid JSON"), { status: 400 });
  }
}

function relayHeaders(upstream) {
  return Object.fromEntries(
    RESPONSE_HEADERS
      .filter((name) => upstream.headers.has(name))
      .map((name) => [name, upstream.headers.get(name)]),
  );
}

async function forward(request, response, providers, payload) {
  const abort = new AbortController();
  response.on("close", () => {
    if (!response.writableEnded) abort.abort();
  });
  const signal = AbortSignal.any([abort.signal, AbortSignal.timeout(180_000)]);
  const requestedSession = request.headers["x-opencode-session"];
  const openCodeSession = typeof requestedSession === "string" && requestedSession
    ? requestedSession
    : randomUUID();
  let lastRetryable;

  for (const [index, provider] of providers.entries()) {
    const body = {
      ...payload,
      ...provider.extraBody,
      model: provider.model,
    };
    for (const field of provider.omitBodyFields || []) delete body[field];
    const headers = { "content-type": "application/json" };
    if (request.headers.accept) headers.accept = request.headers.accept;
    if (provider.forwardOpenCodeSession) headers["x-opencode-session"] = openCodeSession;
    if (provider.apiKey) headers.authorization = `Bearer ${provider.apiKey}`;

    let upstream;
    try {
      upstream = await fetch(`${provider.baseUrl}/chat/completions`, {
        method: "POST",
        headers,
        body: JSON.stringify(body),
        signal,
      });
    } catch (error) {
      if (!provider.retryOnNetworkError) throw error;
      lastRetryable = {
        provider: provider.name || String(index + 1),
        status: 502,
        headers: {},
        body: Buffer.from(JSON.stringify({ error: "Provider unavailable" })),
      };
      console.info(`[fallback] ${provider.name || index + 1} failed before response; continuing`);
      continue;
    }
    console.info(`[fallback] ${provider.name || index + 1} returned HTTP ${upstream.status}`);

    if ((provider.retryStatuses || [429, 404]).includes(upstream.status)) {
      lastRetryable = {
        provider: provider.name || String(index + 1),
        status: upstream.status,
        headers: relayHeaders(upstream),
        body: Buffer.from(await upstream.arrayBuffer()),
      };
      continue;
    }

    response.writeHead(upstream.status, {
      ...relayHeaders(upstream),
      "x-fallback-provider": provider.name || String(index + 1),
    });
    if (upstream.body) await pipeline(Readable.fromWeb(upstream.body), response);
    else response.end();
    return;
  }

  response.writeHead(lastRetryable.status, {
    ...lastRetryable.headers,
    "x-fallback-provider": lastRetryable.provider,
  });
  response.end(lastRetryable.body);
}

export function createFallbackServer({ apiKey, providers, models = ["auto"] }) {
  if (!apiKey || !Array.isArray(providers) || providers.length === 0) {
    throw new Error("Fallback API key and provider list are required");
  }
  if (!Array.isArray(models) || models.length === 0 || models.some((model) => typeof model !== "string" || !model)) {
    throw new Error("At least one valid gateway model is required");
  }

  return createServer(async (request, response) => {
    const path = new URL(request.url, "http://localhost").pathname;
    if (request.method === "GET" && path === "/healthz") {
      response.writeHead(200, { "content-type": "text/plain; charset=utf-8" });
      response.end("ok");
      return;
    }
    if (!isAuthorized(request, apiKey)) {
      sendJson(response, 401, { error: { message: "Unauthorized" } });
      return;
    }
    if (request.method === "GET" && path === "/v1/models") {
      sendJson(response, 200, {
        object: "list",
        data: models.map((id) => ({ id, object: "model", created: 0, owned_by: "local-fallback" })),
      });
      return;
    }
    if (request.method !== "POST" || path !== "/v1/chat/completions") {
      sendJson(response, 404, { error: { message: "Not found" } });
      return;
    }

    let payload;
    try {
      payload = await readJson(request);
    } catch (error) {
      sendJson(response, error.status || 400, { error: { message: error.message } });
      return;
    }
    if (!models.includes(payload.model)) {
      sendJson(response, 400, { error: { message: "Model is not enabled on this gateway" } });
      return;
    }

    try {
      await forward(request, response, providers, payload);
    } catch (error) {
      if (response.headersSent) {
        response.destroy(error);
        return;
      }
      sendJson(response, 502, { error: { message: "Fallback upstream request failed" } });
    }
  });
}

function configuredModels() {
  const values = (process.env.GATEWAY_MODELS || "auto").split(",").map((value) => value.trim()).filter(Boolean);
  if (
    values.length === 0 ||
    values.some((value) => !/^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$/.test(value)) ||
    new Set(values).size !== values.length
  ) {
    throw new Error("GATEWAY_MODELS must be a comma-separated list of unique model IDs");
  }
  return values;
}

export function configuredOpenCodeModels(
  configured = process.env.OPENCODE_MODELS || "",
  excluded = [],
) {
  const models = configured.split(",").map((value) => value.trim()).filter(Boolean);
  const exclusions = (Array.isArray(excluded) ? excluded : excluded.split(","))
    .map((value) => value.trim().toLowerCase())
    .filter(Boolean);
  const validModel = (value) => /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/.test(value);
  if (
    models.some((model) => !validModel(model)) ||
    new Set(models).size !== models.length ||
    exclusions.some((value) => !validModel(value))
  ) {
    throw new Error("OPENCODE_MODELS and blacklist.json must contain valid model IDs");
  }
  return models.filter((model) => !exclusions.some((value) => model.toLowerCase().includes(value)));
}

function configuredBlacklist(value) {
  const validEntry = (entry) => typeof entry === "string" && /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/.test(entry);
  if (
    !value ||
    !Array.isArray(value.providers) ||
    !Array.isArray(value.models) ||
    value.providers.some((entry) => !validEntry(entry)) ||
    value.models.some((entry) => !validEntry(entry)) ||
    new Set(value.providers.map((entry) => entry.toLowerCase())).size !== value.providers.length ||
    new Set(value.models.map((entry) => entry.toLowerCase())).size !== value.models.length
  ) {
    throw new Error("blacklist.json must contain unique string arrays named providers and models");
  }
  return {
    providers: value.providers.map((entry) => entry.toLowerCase()),
    models: value.models.map((entry) => entry.toLowerCase()),
  };
}

function readBlacklist() {
  return configuredBlacklist(JSON.parse(readFileSync(BLACKLIST_PATH, "utf8")));
}

export function configuredProviders(blacklist = readBlacklist()) {
  blacklist = configuredBlacklist(blacklist);
  const copilotBridgeApiKey = process.env.COPILOT_BRIDGE_API_KEY;
  if (!copilotBridgeApiKey) throw new Error("COPILOT_BRIDGE_API_KEY is required");
  const geminiApiKey = process.env.GEMINI_API_KEY;
  if (!geminiApiKey) throw new Error("GEMINI_API_KEY is required");
  const freebuffApiKey = process.env.FREEBUFF_API_KEY;
  if (!freebuffApiKey) throw new Error("FREEBUFF_API_KEY is required");
  const copilotBridgeUrl = process.env.COPILOT_BRIDGE_URL || "http://127.0.0.1:8791/v1";
  const opencodeBridgeUrl = process.env.OPENCODE_BRIDGE_URL || "http://127.0.0.1:8791/opencode/v1";
  const opencodeProviders = configuredOpenCodeModels(process.env.OPENCODE_MODELS || "", blacklist.models).map((model) => ({
    name: `opencode-${model}`,
    baseUrl: opencodeBridgeUrl,
    model,
    apiKey: copilotBridgeApiKey,
    retryStatuses: [400, 401, 402, 403, 404, 429, 502, 503],
    retryOnNetworkError: true,
    forwardOpenCodeSession: true,
  }));
  const copilotProviders = !blacklist.providers.includes("github-copilot")
    ? [{
        name: "opencode-github-copilot",
        baseUrl: copilotBridgeUrl,
        model: "auto",
        apiKey: copilotBridgeApiKey,
        retryStatuses: [404, 429, 502, 503],
        retryOnNetworkError: true,
      }]
    : [];
  return [
    ...opencodeProviders,
    ...copilotProviders,
    {
      name: "google-native",
      baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
      model: "gemini-3.5-flash-lite",
      apiKey: geminiApiKey,
      omitBodyFields: ["store"],
      retryStatuses: [404, 429, 502, 503],
      retryOnNetworkError: true,
    },
    { name: "gemini-proxy", baseUrl: "http://192.168.1.241:8085/v1", model: "gemini-auto" },
    {
      name: "g4f",
      baseUrl: "http://192.168.1.241:1337/v1",
      model: "gemini-3.8-flash",
      extraBody: { provider: "Gemini" },
    },
    {
      name: "freebuff",
      baseUrl: "http://192.168.1.241:8787/v1",
      model: "Solar-Mini-4.5",
      apiKey: freebuffApiKey,
    },
  ];
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const host = process.env.GATEWAY_HOST || process.env.HOST || "0.0.0.0";
  const port = Number(process.env.PORT || 8790);
  const server = createFallbackServer({
    apiKey: process.env.FALLBACK_API_KEY,
    providers: configuredProviders(),
    models: configuredModels(),
  });
  server.listen(port, host, () => {
    console.log(`model fallback gateway listening on ${host}:${port}`);
  });
}

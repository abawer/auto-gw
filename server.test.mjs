import assert from "node:assert/strict";
import { createServer as createHttpServer } from "node:http";
import { after, before, test } from "node:test";
import { configuredOpenCodeModels, configuredProviders, createFallbackServer } from "./server.mjs";

const API_KEY = "test-client-key";
const upstreams = [];
const calls = [];

test("keeps the Chuwi OpenCode allowlist while excluding configured model families", () => {
  assert.deepEqual(
    configuredOpenCodeModels(
      "deepseek-v4.1-flash-free,nemotron-3.5-lightning-free,Big-Pickle",
      "nemotron",
    ),
    ["deepseek-v4.1-flash-free", "Big-Pickle"],
  );
  assert.throws(
    () => configuredOpenCodeModels("big-pickle,big-pickle", "nemotron"),
    /valid model IDs/,
  );
});

test("tries configured OpenCode models first and falls through on payment errors", () => {
  const keys = [
    "COPILOT_BRIDGE_API_KEY",
    "GEMINI_API_KEY",
    "FREEBUFF_API_KEY",
    "OPENCODE_MODELS",
  ];
  const previous = new Map(keys.map((key) => [key, process.env[key]]));
  Object.assign(process.env, {
    COPILOT_BRIDGE_API_KEY: "test-bridge-key",
    GEMINI_API_KEY: "test-gemini-key",
    FREEBUFF_API_KEY: "test-freebuff-key",
    OPENCODE_MODELS: "big-pickle,nemotron-test",
  });
  try {
    const providers = configuredProviders({ providers: [], models: ["nemotron"] });
    assert.deepEqual(
      providers.slice(0, 2).map((provider) => provider.name),
      ["opencode-big-pickle", "opencode-github-copilot"],
    );
    assert.ok(providers[0].retryStatuses.includes(400));
    assert.ok(providers[0].retryStatuses.includes(402));
  } finally {
    for (const [key, value] of previous) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
});

test("can blacklist GitHub Copilot while retaining later fallback providers", () => {
  const keys = [
    "COPILOT_BRIDGE_API_KEY",
    "GEMINI_API_KEY",
    "FREEBUFF_API_KEY",
    "OPENCODE_MODELS",
  ];
  const previous = new Map(keys.map((key) => [key, process.env[key]]));
  Object.assign(process.env, {
    COPILOT_BRIDGE_API_KEY: "test-bridge-key",
    GEMINI_API_KEY: "test-gemini-key",
    FREEBUFF_API_KEY: "test-freebuff-key",
    OPENCODE_MODELS: "big-pickle",
  });
  try {
    const providers = configuredProviders({ providers: ["github-copilot"], models: ["nemotron"] });
    assert.deepEqual(
      providers.slice(0, 3).map((provider) => provider.name),
      ["opencode-big-pickle", "google-native", "gemini-proxy"],
    );
    assert.equal(providers.some((provider) => provider.name === "opencode-github-copilot"), false);
  } finally {
    for (const [key, value] of previous) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
});

async function listen(server) {
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return `http://127.0.0.1:${server.address().port}/v1`;
}

async function close(server) {
  await new Promise((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
}

before(async () => {
  const copilot = createHttpServer(async (request, response) => {
    calls.push({
      provider: "opencode-github-copilot",
      body: JSON.parse(await readBody(request)),
      authorization: request.headers.authorization,
    });
    response.writeHead(429, { "content-type": "application/json" });
    response.end(JSON.stringify({ error: "limited" }));
  });
  const native = createHttpServer(async (request, response) => {
    calls.push({
      provider: "google-native",
      body: JSON.parse(await readBody(request)),
      authorization: request.headers.authorization,
    });
    response.writeHead(429, { "content-type": "application/json" });
    response.end(JSON.stringify({ error: "limited" }));
  });
  const gemini = createHttpServer(async (request, response) => {
    calls.push({ provider: "gemini-proxy", body: JSON.parse(await readBody(request)) });
    response.writeHead(404, { "content-type": "application/json" });
    response.end(JSON.stringify({ error: "model retired" }));
  });
  const g4f = createHttpServer(async (request, response) => {
    calls.push({ provider: "g4f", body: JSON.parse(await readBody(request)) });
    response.writeHead(429, { "content-type": "application/json" });
    response.end(JSON.stringify({ error: "limited" }));
  });
  const freebuff = createHttpServer(async (request, response) => {
    calls.push({
      provider: "freebuff",
      body: JSON.parse(await readBody(request)),
      authorization: request.headers.authorization,
    });
    response.writeHead(200, { "content-type": "text/event-stream" });
    response.end("data: {\"choices\":[]}\n\n");
  });
  const copilotUrl = await listen(copilot);
  const nativeUrl = await listen(native);
  const geminiUrl = await listen(gemini);
  const g4fUrl = await listen(g4f);
  const freebuffUrl = await listen(freebuff);
  upstreams.push(copilot, native, gemini, g4f, freebuff);
  const gateway = createFallbackServer({
    apiKey: API_KEY,
    providers: [
      {
        name: "opencode-github-copilot",
        baseUrl: copilotUrl,
        model: "auto",
        apiKey: "copilot-bridge-key",
        retryStatuses: [404, 429, 502, 503],
        retryOnNetworkError: true,
      },
      {
        name: "google-native",
        baseUrl: nativeUrl,
        model: "gemini-3.5-flash-lite",
        apiKey: "native-test-key",
        omitBodyFields: ["store"],
      },
      { baseUrl: geminiUrl, model: "gemini-auto" },
      { baseUrl: g4fUrl, model: "gemini-3.8-flash", extraBody: { provider: "Gemini" } },
      { baseUrl: freebuffUrl, model: "Solar-Mini-4.5", apiKey: "freebuff-test-key" },
    ],
  });
  const gatewayUrl = await listen(gateway);
  upstreams.push(gateway);
  process.env.TEST_GATEWAY_URL = gatewayUrl.replace(/\/v1$/, "");
});

after(async () => {
  await Promise.all(upstreams.map(close));
});

async function readBody(request) {
  const chunks = [];
  for await (const chunk of request) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8");
}

test("tries native Copilot and Gemini before proxies and preserves the successful SSE stream", async () => {
  const response = await fetch(`${process.env.TEST_GATEWAY_URL}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${API_KEY}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({
      model: "auto",
      stream: true,
      store: true,
      messages: [{ role: "user", content: "hi" }],
    }),
  });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("content-type"), "text/event-stream");
  assert.equal(await response.text(), "data: {\"choices\":[]}\n\n");
  assert.deepEqual(calls.map((call) => call.provider), [
    "opencode-github-copilot",
    "google-native",
    "gemini-proxy",
    "g4f",
    "freebuff",
  ]);
  assert.equal(calls[0].body.model, "auto");
  assert.equal(calls[0].authorization, "Bearer copilot-bridge-key");
  assert.equal(calls[1].body.model, "gemini-3.5-flash-lite");
  assert.equal(calls[1].body.store, undefined);
  assert.equal(calls[1].authorization, "Bearer native-test-key");
  assert.equal(calls[2].body.model, "gemini-auto");
  assert.equal(calls[2].body.store, true);
  assert.equal(calls[3].body.model, "gemini-3.8-flash");
  assert.equal(calls[3].body.provider, "Gemini");
  assert.equal(calls[4].body.model, "Solar-Mini-4.5");
  assert.equal(calls[4].authorization, "Bearer freebuff-test-key");
});

test("falls through when the native Copilot bridge is unreachable", async () => {
  const unavailable = createHttpServer((_request, response) => response.destroy());
  const unavailableUrl = await listen(unavailable);
  upstreams.push(unavailable);
  let backupCalls = 0;
  const backup = createHttpServer((_request, response) => {
    backupCalls += 1;
    response.writeHead(200);
    response.end("ok");
  });
  const backupUrl = await listen(backup);
  upstreams.push(backup);
  const gateway = createFallbackServer({
    apiKey: API_KEY,
    providers: [
      { baseUrl: unavailableUrl, model: "auto", retryOnNetworkError: true },
      { baseUrl: backupUrl, model: "backup" },
    ],
  });
  const gatewayUrl = await listen(gateway);
  upstreams.push(gateway);
  const response = await fetch(`${gatewayUrl.replace(/\/v1$/, "")}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${API_KEY}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({ model: "auto", messages: [] }),
  });
  assert.equal(response.status, 200);
  assert.equal(await response.text(), "ok");
  assert.equal(backupCalls, 1);
});

test("does not retry a non-429 response", async () => {
  const unavailable = createHttpServer((_request, response) => {
    response.writeHead(503, { "content-type": "application/json" });
    response.end('{"error":"unavailable"}');
  });
  const unavailableUrl = await listen(unavailable);
  upstreams.push(unavailable);
  let backupCalls = 0;
  const backup = createHttpServer((_request, response) => {
    backupCalls += 1;
    response.writeHead(200);
    response.end("unexpected");
  });
  const backupUrl = await listen(backup);
  upstreams.push(backup);
  const gateway = createFallbackServer({
    apiKey: API_KEY,
    providers: [{ baseUrl: unavailableUrl, model: "primary" }, { baseUrl: backupUrl, model: "backup" }],
  });
  const gatewayUrl = await listen(gateway);
  upstreams.push(gateway);
  const response = await fetch(`${gatewayUrl.replace(/\/v1$/, "")}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${API_KEY}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({ model: "auto", messages: [] }),
  });
  assert.equal(response.status, 503);
  assert.equal(await response.text(), '{"error":"unavailable"}');
  assert.equal(backupCalls, 0);
});

test("rejects requests without the gateway key", async () => {
  const gatewayUrl = process.env.TEST_GATEWAY_URL;
  const response = await fetch(`${gatewayUrl}/v1/models`);
  assert.equal(response.status, 401);
});

test("serves only the configured model allowlist", async () => {
  const gateway = createFallbackServer({
    apiKey: API_KEY,
    providers: [{ baseUrl: "http://127.0.0.1:1/v1", model: "unused" }],
    models: ["auto", "google/gemini-3.5-flash-lite"],
  });
  const gatewayUrl = await listen(gateway);
  upstreams.push(gateway);
  const response = await fetch(`${gatewayUrl}/models`, {
    headers: { authorization: `Bearer ${API_KEY}` },
  });
  const result = await response.json();
  assert.deepEqual(result.data.map((model) => model.id), ["auto", "google/gemini-3.5-flash-lite"]);
  assert.equal(result.data.some((model) => model.id.toLowerCase().includes("nemotron")), false);

  const rejected = await fetch(`${gatewayUrl}/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${API_KEY}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({ model: "opencode/nemotron-free", messages: [] }),
  });
  assert.equal(rejected.status, 400);
});

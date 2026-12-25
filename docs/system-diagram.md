# System diagram — design

Status: **implemented**. The diagram below shows the live wiring: the gateway
container (`src/gateway/`), the provider families discovered by
`src/ops/config.py`, and the MCP tool bridge child (`src/headless/mcp_bridge/`).

## Components

```mermaid
flowchart LR
  subgraph Clients["Clients"]
    PI["Pi agents<br/>OpenAI-compatible"]
    OC["OpenCode<br/>OpenAI-compatible"]
    CC["Claude Code<br/>Anthropic Messages"]
  end

  subgraph Server["Gateway container :8790"]
    GW["Fallback gateway<br/>/v1/chat/completions + /v1/messages<br/>routing, rotation, cooldowns, stats"]
    BL["blacklist.json<br/>read-only model filter"]
    BRIDGE["MCP tool bridge<br/>POST /internal/bridge/call<br/>loopback only"]
  end

  subgraph Providers["Provider chain (fallback order)"]
    OCAPI["OpenCode inference API<br/>API-key mode"]
    OCCLI["OpenCode CLI<br/>headless"]
    CODEX["Codex CLI<br/>headless, user-signed"]
    FREEPI["free-pi CLI<br/>headless, user-signed"]
    KILO["Kilo free models<br/>keyless catalog"]
    ZAI["Z.AI free models<br/>static list"]
    GEM["Gemini native API"]
    FREE["Freebuff :8787"]
  end

  subgraph Tooling["Tool execution on headless providers"]
    MCP["stdio MCP child 'gwbridge'<br/>tools = this request's tools"]
    CLIENTTOOLS["Client executes tools<br/>on its own machine"]
  end

  PI -->|"auto"| GW
  OC -->|"fallback/auto"| GW
  CC -->|"auto"| GW
  BL -.->|"model filters"| GW
  GW --> OCAPI
  GW --> OCCLI
  GW --> CODEX
  GW --> FREEPI
  GW --> KILO
  GW --> ZAI
  GW --> GEM
  GW --> FREE
  OCCLI -.->|"tools present"| MCP
  CODEX -.->|"tools present"| MCP
  FREEPI -.->|"tools present"| MCP
  MCP -->|"tools/call blocks"| BRIDGE
  GW -.->|"returns tool_calls / tool_use"| CLIENTTOOLS
  CLIENTTOOLS -.->|"next request carries tool results"| GW
```

## Reading the diagram

- Clients see a single model (`auto`) and a single endpoint; they never learn
  which provider and model answered except through the `X-Fallback-Provider`
  / `X-Fallback-Model` response headers and `GET /stats`.
- The provider chain is ordered: OpenCode (API or headless CLI), Codex CLI,
  free-pi, Kilo, Z.AI, Gemini, Freebuff. See
  [`request-flow.md`](request-flow.md) for the discovery rules per family.
- Only headless providers use the tool bridge; HTTP-API providers call tools
  natively upstream. See [`mcp-tool-bridge.md`](mcp-tool-bridge.md).
- Everything runs in the gateway container: one port (`8790`), no sidecar for
  tool execution. Tokens and catalogs stay server-side.

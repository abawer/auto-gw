# System diagram

```mermaid
flowchart LR
  subgraph NUC
      PI["Pi agents<br/>model: auto"]
      OC["OpenCode<br/>model: fallback/auto"]
  end

  subgraph CHUWI
    GW["Fallback Gateway :8790<br/>model list and routing"]
    BL["blacklist.json<br/>providers: github-copilot<br/>models: nemotron"]
    BR["Auth Bridge 127.0.0.1:8791"]
    DB[("OpenCode DB<br/>read-only")]
    GEM["Gemini native API"]
    GWEB["Gemini web proxy :8085"]
    G4F["g4f :1337"]
    FREE["Freebuff :8787"]
  end

  PI -->|"auto"| GW
  OC -->|"fallback/auto"| GW
  BL -. read-only policy .-> GW
  BL -. read-only policy .-> BR

  GW -->|"OpenCode model candidates"| BR
  BR --> DB
  BR -->|"OpenCode Go"| ZEN["OpenCode inference API"]

  GW -. "GitHub Copilot skipped by blacklist" .-> COP["Copilot bridge route"]
  GW -->|"fallback"| GEM
  GW --> GWEB
  GW --> G4F
  GW --> FREE
```

The NUC stores only the gateway URL, client key, and `auto` model entry.
Provider credentials and model selection live on Chuwi. OpenCode errors such as
quota exhaustion or unavailable models advance to the next configured
candidate/provider.

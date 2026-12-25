# Tool-call coverage — design

Status: **implemented** in [`tests/exerciser.py`](../tests/exerciser.py). Run it
after changes to clients, API surfaces, provider paths, or tool handling.

## What it does

`tests/exerciser.py` drives both client surfaces (OpenAI-compatible
`/v1/chat/completions` and Anthropic `/v1/messages`) through one tool flow —
create a file, edit it, then read it back with the shell — against every
provider the gateway reports in `GET /stats`, reading the current front with
`GET /candidate` and rotating the queue with `POST /cooldown` (intentional
rotation, not a failure cooldown) between rounds.
Tool calls are executed by the harness, exactly where a client would execute
them.

## Sandboxing

Nothing outside a fresh temporary directory is read or written. The shell tool
runs inside `bubblewrap` when it is installed (read-only filesystem, private
network and process namespaces, the sandbox as working directory) and otherwise
falls back to a confined `sh -c` with a clean environment, a 20 s timeout, a
denylist for network/privilege tools, and absolute paths mapped into the sandbox
the same way the file tools map them.

## Host resolution

It is a plain HTTP client: it knows nothing about Docker. It takes the host from
`ops.management.docker_host()` — the same resolver the CLI uses, so
`DOCKER_TEST_HOST` / `DOCKER_HOST` are honoured — and `--base-url` overrides it.
`http://127.0.0.1:8790` is the last resort. If the gateway does not answer
`/healthz`, the run aborts before the first case instead of reporting a screen
of skips.

## Self-check

`--self-check` skips all of that: it starts a gateway in-process in front of a
deterministic stub model (one provider of which always refuses), so the
exerciser's own surfaces, sandbox, judging and skip classification can be
checked with no model calls and no network.

```sh
./tests/exerciser.py                     # host from ./cli check / Docker resolver
./tests/exerciser.py --self-check        # stub gateway, checks the tool itself
./tests/exerciser.py --clients anthropic --timeout 120
./tests/exerciser.py --provider kilo                # only Kilo candidates
./tests/exerciser.py --model glm-5.3-flash          # only this model id
./tests/exerciser.py --base-url http://other-host:8790
```

`--provider` (provider family, e.g. `kilo`) and `--model` (exact model id)
restrict the run to matching candidates; the queue is rotated to the first match
and stops once all matching candidates are covered. An unmatched filter aborts
with exit status `2`.

## Outcomes and attribution

The report separates all three outcomes and never counts a skip as a pass:

- `PASS` — the model created the file, edited it to the expected content, and
  read that content back through the shell tool.
- `FAIL` — the provider answered but the file never reached that state (for
  example the model replied without calling a tool).
- `SKIP` — the intended provider served nothing (429, quota, timeout, so the
  gateway fell back to another provider) or the walk never reached it.

Attribution comes from `GET /stats` counter deltas, not from the response
`model` field: fallback happens inside the gateway, so the model that answered
is the one whose success counter moved. Exit status is `1` when any case failed,
`2` when the gateway is unreachable, `0` otherwise.

# Development workflow — design

Status: **implemented**. Tooling is configured in `pyproject.toml`, `requirements-dev.txt`,
`.pre-commit-config.yaml`, and `tests/`.

## Tooling

### Ruff

Ruff (Python linter + formatter) runs on commit via pre-commit hooks and at push via pre-push hooks:

- **Format:** `ruff format src tests cli` — enforces PEP 8 line length (88), quotes, trailing commas, etc.
- **Lint:** `ruff check src tests cli` — enforces `E`/`W`/`F`/`I`/`UP`/`B`/`SIM`/`C4`/`N`/`RUF`/`S`/`PTH`/`PT`/`RET`/`ARG`/`ERA`/`T20`/`ANN`/`PLR0915` rules.
  - `ANN` rules require type annotations for all functions in `src/`; tests are exempt.
  - `E501` (long string literals) and `S101` (`assert`) are globally ignored.
  - Tests get a narrow per-file ignore list.

### Pre-commit hooks

Install once per clone:

```sh
pre-commit install                       # runs Ruff at commit time
pre-commit install --hook-type pre-push # runs pytest at push time
```

- Commit hooks: run `ruff format` + `ruff check` on changed files; abort if anything needs fixing.
- Push hooks: run full test suite (`pytest`) before allowing push (~30s; docs-only changes skip pytest).

### Testing

#### Unit tests

```sh
python3 -m pytest tests/ -v           # run all tests with verbose output
python3 -m pytest tests/test_config.py  # run a specific test file
```

Tests use unittest style with pytest assertions (`assert`, `pytest.raises`). Helpers are in `tests/gateway_support.py`.

#### Integration tests: `tests/exerciser.py`

Drives both client surfaces (OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`) through one tool flow — create a file, edit it, then read it back with the shell — against every provider reported by `GET /stats`.

```sh
./tests/exerciser.py                     # host from ./cli check / Docker resolver
./tests/exerciser.py --self-check        # stub gateway, checks the tool itself
./tests/exerciser.py --clients anthropic --timeout 120
./tests/exerciser.py --provider kilo                # only Kilo candidates
./tests/exerciser.py --model glm-5.3-flash          # only this model id
./tests/exerciser.py --base-url http://other-host:8790
```

- `--provider` and `--model` restrict the run; unmatched filter aborts with exit status `2`.
- Outcomes: `PASS` (model completed flow), `FAIL` (model answered but didn't complete), `SKIP` (gateway fell back or never reached candidate).
- Attribution from `GET /stats` counter deltas (not response `model` field, since fallback happens inside the gateway).
- Exit status: `1` if any case failed, `2` if gateway unreachable, `0` otherwise.

See [`docs/tool-call-coverage.md`](tool-call-coverage.md) for design details.

## Code style

- Short functions: `PLR0915` caps `src/` at 30 statements per function.
- Extract helpers for distinct steps; avoid copy-pasting.
- Tests mirror modules: `tests/test_<module>.py` (unittest style).
- Annotate every function in `src/` (parameters and return types).
- `from __future__ import annotations` when annotations reference types not yet defined or to avoid import cycles.
- Small single-purpose modules; private helpers prefixed `_`.
- Use `pathlib` for test paths (not `/tmp/...`).

## Updating dependencies

- Runtime dependencies: none (stdlib only).
- Dev dependencies: update pins in `requirements-dev.txt` and re-run `pip install -r requirements-dev.txt`.
- Vendor CLIs: update `Dockerfile` pins (`opencode --version`, `CODEX_RELEASE`) and adjust `FREEPI_NO_AUTO_UPDATE=1`/`OPENCODE_DISABLE_AUTOUPDATE=1` as needed.
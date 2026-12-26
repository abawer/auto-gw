# CLI output is intentionally written to stdout/stderr.
# ruff: noqa: T201
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

MAIN_CONTAINER = "model-fallback-gateway"
COMPOSE_SERVICES = ("gateway", "freebuff-proxy")
# Durable gateway state (scores, counters, rotations) lives on this volume;
# purge removes it so a purge starts with a clean slate.
STATE_VOLUME = "gateway-db"
HEALTH_ENDPOINTS = (
    ("gateway", "/healthz", 8790),
    ("freebuff-proxy", "/healthz", 8787),
)
STATS_STARTUP_RETRIES = 3
STATS_STARTUP_RETRY_SECONDS = 1.0
INSTALL_CONFIG_NAMES = (
    "gateway.env",
    "freebuff.env",
    "blacklist.json",
)


def project_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def _run(args: object, **kwargs: object) -> subprocess.CompletedProcess[object]:
    return subprocess.run(args, **kwargs)  # noqa: S603 - fixed argv, no shell


def docker_host() -> str:
    """Host that serves the stack: DOCKER_TEST_HOST, else the Docker endpoint, else localhost."""
    configured = os.environ.get("DOCKER_TEST_HOST")
    if configured:
        return configured
    endpoint = os.environ.get("DOCKER_HOST", "").strip()
    if endpoint and not endpoint.startswith("unix://"):
        hostname = urlsplit(endpoint).hostname or ""
        if hostname and hostname not in {"127.0.0.1", "localhost", "::1"}:
            return f"[{hostname}]" if ":" in hostname else hostname
    return "localhost"


def living_setup() -> list[str] | None:
    """Return container IDs for the compose project, or None if unknown."""
    result = _run(
        ["docker", "compose", "ps", "-aq"],
        cwd=project_dir(),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _confirm(prompt: str) -> bool:
    print(prompt, end="", flush=True)
    answer = sys.stdin.readline()
    if not answer:
        return False
    return answer.strip().lower() in {"y", "yes"}


def confirm_replace() -> bool:
    return _confirm(
        "A living setup already exists on this system. "
        "Deploy will replace it. Continue? [Y/N]: ",
    )


def confirm_purge() -> bool:
    return _confirm(
        "Purge will stop/remove services, delete configs in the installation folder, "
        f"and remove the {STATE_VOLUME} Docker volume. This cannot be undone. "
        "Continue? [Y/N]: ",
    )


def cmd_deploy(_args: argparse.Namespace) -> int:
    existing = living_setup()
    if existing is None:
        print(
            "Warning: unable to determine whether a living setup exists; "
            "deploy may replace an existing setup.",
            file=sys.stderr,
        )
        if not confirm_replace():
            print("Aborted.")
            return 1
    elif existing and not confirm_replace():
        print("Aborted.")
        return 1
    from src.ops.deploy import main as deploy_main

    return int(deploy_main())


def _http_status(url: str, timeout: float = 5) -> tuple[int | None, str | None]:
    try:
        with urlopen(url, timeout=timeout) as response:  # noqa: S310 - configured upstream URL
            return response.status, None
    except HTTPError as error:
        return error.code, None
    except (URLError, TimeoutError, ValueError) as error:
        reason = getattr(error, "reason", error)
        return None, str(reason)


def _compose_ps() -> subprocess.CompletedProcess[str]:
    return _run(
        ["docker", "compose", "ps", "--format", "json"],
        cwd=project_dir(),
        capture_output=True,
        text=True,
        check=False,
    )


def _parse_compose_ps(output: str) -> list[object]:
    """Parse docker compose ps --format json output (JSON lines or array)."""
    output = output.strip()
    if not output:
        return []
    try:
        data = json.loads(output)
    except Exception:
        # docker compose may emit one JSON object per line
        items = []
        for line in output.splitlines():
            line = line.strip()
            if not line:
                continue
            with contextlib.suppress(ValueError):
                items.append(json.loads(line))
        return items
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    return []


def _service_statuses() -> tuple[list[object] | None, str | None]:
    result = _compose_ps()
    if result.returncode != 0:
        return None, (result.stderr or result.stdout or "").strip()
    return _parse_compose_ps(result.stdout), None


def _service_detail(item: Mapping[str, object]) -> tuple[bool, str]:
    state = item.get("State") or "unknown"
    health = item.get("Health") or ""
    detail = f"state={state}"
    if health:
        detail += f" health={health}"
    ok = state == "running" and health in {"", "healthy"}
    return ok, detail


def _print_service(description: str, item: Mapping[str, object]) -> bool:
    ok, detail = _service_detail(item)
    print(f"{'OK' if ok else 'FAIL':4}  {description}: {detail}")
    return ok


def _find_service(by_service: Mapping[str, object], service: str) -> object:
    item = by_service.get(service)
    if item is not None:
        return item
    # fall back to matching by container/service name fragment
    return next(
        (v for k, v in by_service.items() if service in k or k in service),
        None,
    )


def _check_compose_services() -> bool:
    print("== docker compose services ==")
    statuses, error = _service_statuses()
    if statuses is None:
        print(f"FAIL  unable to query docker compose: {error}")
        return False
    by_service = {}
    for item in statuses:
        by_service[item.get("Service") or item.get("Name") or ""] = item
    ok = True
    seen = set()
    for service in COMPOSE_SERVICES:
        item = _find_service(by_service, service)
        if item is None:
            print(f"FAIL  {service}: not found")
            ok = False
            continue
        seen.add(item.get("Service") or item.get("Name") or service)
        name = item.get("Name") or service
        if not _print_service(f"{service} ({name})", item):
            ok = False
    for name, item in by_service.items():
        key = item.get("Service") or item.get("Name") or name
        if key in seen or name in COMPOSE_SERVICES:
            continue
        if not _print_service(name, item):
            ok = False
    return ok


def _check_reachability(host: str) -> bool:
    print(f"== reachability (host={host}) ==")
    ok = True
    for name, path, port in HEALTH_ENDPOINTS:
        url = f"http://{host}:{port}{path}"
        status, err = _http_status(url)
        if status is not None and 200 <= status < 300:
            print(f"OK    {name}: {url} (HTTP {status})")
        elif status is not None:
            # 4xx means reachable but health endpoints prefer 2xx; 5xx is a failure.
            print(f"FAIL  {name}: {url} (HTTP {status})")
            ok = False
        else:
            print(f"FAIL  {name}: {url} ({err})")
            ok = False
    return ok


def _check_gateway_models(host: str) -> bool:
    """True when the gateway still advertises `auto`."""
    models_url = f"http://{host}:8790/v1/models"
    status, err = _http_status(models_url)
    if status != 200:
        detail = f"HTTP {status}" if status is not None else str(err)
        print(f"FAIL  gateway-models: {models_url} ({detail})")
        return False
    try:
        with urlopen(models_url, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        ids = [m.get("id") for m in payload.get("data", []) if isinstance(m, dict)]
    except Exception as error:
        ids = None
        err = str(error)
    if ids and "auto" in ids:
        print(f"OK    gateway-models: auto advertised ({models_url})")
        return True
    print(f"FAIL  gateway-models: auto not advertised at {models_url} ({ids or err})")
    return False


def cmd_check(_args: argparse.Namespace) -> int:
    host = docker_host()
    ok = _check_compose_services()
    ok = _check_reachability(host) and ok
    ok = _check_gateway_models(host) and ok
    print("== result ==")
    if ok:
        print("OK    all checks passed")
        return 0
    print("FAIL  one or more checks failed")
    return 1


def _fetch_stats_payload(url: str) -> dict[str, object] | None:
    # Right after deploy/start, gateway discovery runs before port 8790 is
    # bound; retry briefly so `./cli stats` does not fail on that startup race.
    status, err = None, None
    for attempt in range(STATS_STARTUP_RETRIES):
        status, err = _http_status(url)
        if status is not None:
            break
        if attempt + 1 < STATS_STARTUP_RETRIES:
            time.sleep(STATS_STARTUP_RETRY_SECONDS)
    if status != 200:
        detail = err if err else f"HTTP {status}"
        print(f"FAIL  stats: {url} ({detail})")
        return None
    try:
        with urlopen(url, timeout=5) as response:  # noqa: S310 - configured upstream URL
            return json.loads(response.read().decode("utf-8"))
    except Exception as error:
        print(f"FAIL  stats: {url} ({error})")
        return None


_STATS_TABLE_HEADERS = (
    "MODEL",
    "PROVIDER",
    "SCORE",
    "REQUESTS",
    "ROTATED",
    "LAST USED",
    "LAST ERROR",
    "ERROR REASON",
)
_STATS_TABLE_NUMERIC_COLUMNS = frozenset({2, 3, 4, 5, 6})


def _stats_score_text(value: object, *, estimated: bool = False) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "-" if value is None else str(value)
    text = f"{float(value):.2f}"
    return f"~{text}" if estimated else text


def _stats_reason_text(value: object, limit: int = 96) -> str:
    if not isinstance(value, str) or not value.strip():
        return "-"
    text = " ".join(value.split())
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def _stats_count_text(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        return "0"
    return str(value)


def _stats_rows(proxies: Mapping[str, object] | list[object]) -> list[tuple[str, ...]]:
    entries: list[tuple[str, dict[str, object]]] = []
    if isinstance(proxies, dict):
        for provider, models in proxies.items():
            if not isinstance(models, list):
                continue
            for model in models:
                if isinstance(model, dict):
                    entries.append((str(provider), model))
    else:
        for model in proxies:
            if isinstance(model, dict):
                entries.append(("", model))
    rows = []
    for provider, model in entries:
        raw_requests = model.get("requests")
        requests = raw_requests if isinstance(raw_requests, dict) else {}
        last_non_transient = model.get("last_non_transient_error_at")
        score_source = model.get("score_source")
        estimated = model.get("score_estimated") is True or (
            isinstance(score_source, str)
            and (score_source == "spec_prior" or score_source.startswith("fuzzy:"))
        )
        rows.append(
            (
                str(model.get("name") or model.get("model") or ""),
                provider or str(model.get("provider") or ""),
                _stats_score_text(model.get("score"), estimated=estimated),
                _stats_count_text(requests.get("total")),
                _stats_count_text(model.get("rotated")),
                str(model.get("last_used_at") or "-"),
                f"NT: {last_non_transient}" if last_non_transient else "-",
                _stats_reason_text(model.get("last_error")),
            ),
        )
    return rows


def _render_stats_row(cells: list[str], widths: list[int]) -> str:
    rendered = []
    for index, cell in enumerate(cells):
        if index in _STATS_TABLE_NUMERIC_COLUMNS:
            rendered.append(cell.rjust(widths[index]))
        else:
            rendered.append(cell.ljust(widths[index]))
    return "  ".join(rendered).rstrip()


def _print_stats_table(rows: list[tuple[str, ...]]) -> None:
    widths = [len(header) for header in _STATS_TABLE_HEADERS]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    headers = list(_STATS_TABLE_HEADERS)
    print(_render_stats_row(headers, widths))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(_render_stats_row(list(row), widths))


def _print_stats_proxies(proxies: Mapping[str, object] | list[object]) -> None:
    rows = _stats_rows(proxies)
    if not rows:
        if isinstance(proxies, dict) and proxies:
            print("(no models)")
        else:
            print("proxies: (none)")
        return
    _print_stats_table(rows)


def cmd_stats(_args: argparse.Namespace) -> int:
    url = f"http://{docker_host()}:8790/stats"
    payload = _fetch_stats_payload(url)
    if payload is None:
        return 1
    print(f"== gateway stats ({url}) ==")
    print(f"started_at: {payload.get('started_at')}")
    print(f"last_used_at: {payload.get('last_used_at')}")
    current = payload.get("current")
    if current:
        print(f"current: {current.get('provider')}/{current.get('model')}")
    totals = payload.get("totals") or {}
    print(
        f"totals: requests={totals.get('total', 0)} rotated={totals.get('rotated', 0)}",
    )
    proxies = payload.get("proxies") or {}
    if proxies:
        print()
    _print_stats_proxies(proxies)
    return 0


def _logs_command(args: argparse.Namespace) -> list[str]:
    if getattr(args, "all", False):
        cmd = ["docker", "compose", "logs"]
    else:
        cmd = ["docker", "logs"]
    if getattr(args, "follow", False):
        cmd.append("-f")
    tail = getattr(args, "tail", None)
    if tail is not None:
        cmd.extend(["--tail", str(tail)])
    if not getattr(args, "all", False):
        cmd.append(MAIN_CONTAINER)
    return cmd


def cmd_logs(args: argparse.Namespace) -> int:
    result = _run(_logs_command(args), cwd=project_dir(), check=False)
    return result.returncode


def _install_config_dir() -> Path:
    # Runtime install config folder created by deploy (only this folder is purged).
    return Path.home() / ".config" / "model-fallback-gateway"


def _purge_targets(config_dir: Path) -> list[Path]:
    targets = []
    base = config_dir.resolve()
    for name in INSTALL_CONFIG_NAMES:
        path = config_dir / name
        if path.is_symlink():
            # Never follow/delete symlinked config targets.
            continue
        if not path.exists() or not path.is_file():
            continue
        resolved = path.resolve()
        # Guard: only delete known files within the installation config folder.
        if resolved.parent == base and resolved.name == name:
            targets.append(path)
    # Also remove the deploy marker file if present (install-folder only).
    marker = config_dir / ".client-key-print-pending"
    if marker.exists() and marker.is_file() and not marker.is_symlink():
        resolved = marker.resolve()
        if resolved.parent == base and resolved.name == marker.name:
            targets.append(marker)
    return targets


def _print_purge_plan(cwd: Path, config_dir: Path, targets: list[Path]) -> None:
    print("Purge plan:")
    print(f"- stop/remove compose services in {cwd}")
    print(f"- remove Docker volume {STATE_VOLUME} (gateway state)")
    if targets:
        print(f"- delete install-folder configs in {config_dir}:")
        for path in targets:
            print(f"  - {path}")
    else:
        print(f"- no install-folder configs to delete in {config_dir}")


def _run_compose_down(cwd: Path) -> bool:
    result = _run(
        ["docker", "compose", "down", "--remove-orphans"], cwd=cwd, check=False
    )
    if result.returncode != 0:
        print("docker compose down failed.", file=sys.stderr)
    return result.returncode == 0


def _remove_state_volume() -> bool:
    """Delete the gateway state volume (after its containers are down)."""
    result = _run(["docker", "volume", "rm", STATE_VOLUME], check=False)
    if result.returncode == 0:
        return True
    # A missing volume is already purged; treat that as success.
    message = f"{result.stderr or result.stdout or ''}".strip()
    if "no such volume" in message.lower() or "not found" in message.lower():
        return True
    print(f"docker volume rm {STATE_VOLUME} failed: {message}", file=sys.stderr)
    return False


def _delete_purge_targets(
    config_dir: Path, targets: list[Path]
) -> tuple[list[Path], bool]:
    deleted = []
    ok = True
    for path in targets:
        try:
            # Re-check containment at deletion time.
            resolved = path.resolve()
            base = config_dir.resolve()
            if not (base == resolved or base in resolved.parents):
                print(f"skipping non-install path: {path}", file=sys.stderr)
                ok = False
                continue
            if path.exists() or path.is_symlink():
                path.unlink()
                deleted.append(path)
        except OSError as error:
            print(f"failed to delete {path}: {error}", file=sys.stderr)
            ok = False
    return deleted, ok


def _purge_codex_home(config_dir: Path) -> Path | None:
    target = config_dir / "codex-home"
    if not target.exists() and not target.is_symlink():
        return None
    base = config_dir.resolve()
    resolved = target.resolve() if target.exists() else target
    if resolved != base and base not in resolved.parents:
        print(f"skipping non-install path: {target}", file=sys.stderr)
        return None
    if target.is_symlink():
        print(f"skipping symlinked path: {target}", file=sys.stderr)
        return None
    return target


def cmd_purge(_args: argparse.Namespace) -> int:
    cwd = project_dir()
    config_dir = _install_config_dir()
    targets = _purge_targets(config_dir)
    codex_home = _purge_codex_home(config_dir)
    plan_targets = list(targets)
    if codex_home is not None:
        plan_targets = [*plan_targets, codex_home]
    _print_purge_plan(cwd, config_dir, plan_targets)
    if not confirm_purge():
        print("Aborted.")
        return 1
    ok = _run_compose_down(cwd)
    volume_ok = _remove_state_volume()
    deleted, deleted_ok = _delete_purge_targets(config_dir, targets)
    # Remove the managed Codex home directory tree (not handled by the
    # file-only deletion above).
    if codex_home is not None and codex_home.exists():
        try:
            shutil.rmtree(codex_home)
            deleted.append(codex_home)
        except OSError as error:
            print(f"failed to delete {codex_home}: {error}", file=sys.stderr)
            deleted_ok = False
    ok = ok and deleted_ok and volume_ok
    for path in deleted:
        print(f"deleted {path}")
    if volume_ok:
        print(f"removed Docker volume {STATE_VOLUME}")
    if ok:
        print("Purge complete.")
        return 0
    print("Purge incomplete.")
    return 1


def cmd_next(args: argparse.Namespace) -> int:
    url = f"http://{docker_host()}:8790/cooldown"
    body = json.dumps({"scope": args.scope}).encode("utf-8")
    req = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=5) as response:  # noqa: S310 - configured upstream URL
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace") if error.fp else ""
        print(f"FAIL  next: {url} (HTTP {error.code}) {detail}".strip())
        return 1
    except Exception as error:
        print(f"FAIL  next: {url} ({error})")
        return 1
    cooled = data.get("cooled_down") or {}
    nxt = data.get("next")
    if not cooled:
        print("No rotation: no other candidate available")
        return 0
    print(
        f"Rotated {cooled.get('name')} ({cooled.get('model')}) "
        f"[scope={cooled.get('scope')}]"
    )
    if nxt:
        print(f"Next available: {nxt.get('name')} ({nxt.get('model')})")
    else:
        print("Next available: (none)")
    return 0


def _prog_name() -> str:
    """Usage name from the invoked executable (./cli -> cli), else cli."""
    name = Path(sys.argv[0]).name if sys.argv else ""
    if name.endswith(".py"):
        name = name[:-3]
    return name or "cli"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_prog_name(),
        description="Deploy and manage the model-fallback-gateway.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    deploy = sub.add_parser("deploy", help="Deploy (or replace) the gateway stack.")
    deploy.set_defaults(func=cmd_deploy)

    check = sub.add_parser("check", help="Check health of the running setup.")
    check.set_defaults(func=cmd_check)

    logs = sub.add_parser("logs", help="Show service logs.")
    logs.add_argument(
        "-a", "--all", action="store_true", help="Show logs for all services."
    )
    logs.add_argument("-f", "--follow", action="store_true", help="Follow log output.")
    logs.add_argument(
        "-n", "--tail", help="Number of lines to show from the end of logs."
    )
    logs.set_defaults(func=cmd_logs)

    stats = sub.add_parser("stats", help="Show gateway usage stats.")
    stats.set_defaults(func=cmd_stats)

    purge = sub.add_parser(
        "purge",
        help=(
            "Stop/remove services, delete configs in the installation folder, "
            "and remove the gateway state volume (asks for confirmation)."
        ),
    )
    purge.set_defaults(func=cmd_purge)

    nxt = sub.add_parser(
        "next",
        help="Rotate away from the current model to the next available one.",
    )
    nxt.add_argument(
        "--scope",
        choices=("provider", "model"),
        default="model",
        help="Rotation scope (default: model; provider rotates the whole family).",
    )
    nxt.set_defaults(func=cmd_next)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

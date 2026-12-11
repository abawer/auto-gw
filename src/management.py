import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

MAIN_CONTAINER = "model-fallback-gateway"
COMPOSE_SERVICES = ("gateway", "freebuff-proxy", "g4f", "gemini-web")
HEALTH_ENDPOINTS = (
    ("gateway", "/healthz", 8790),
    ("freebuff-proxy", "/healthz", 8787),
    ("g4f", "/", 1337),
    ("gemini-web", "/", 8085),
)
INSTALL_CONFIG_NAMES = (
    "gateway.env",
    "freebuff.env",
    "blacklist.json",
)


def project_dir():
    return Path(__file__).resolve().parent.parent


def _run(args, **kwargs):
    return subprocess.run(args, **kwargs)


def _docker_host():
    return os.environ.get("DOCKER_TEST_HOST") or "localhost"


def living_setup(cwd=None, run=None):
    """Return container IDs for the compose project, or None if unknown."""
    run = _run if run is None else run
    cwd = project_dir() if cwd is None else cwd
    result = run(
        ["docker", "compose", "ps", "-aq"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _confirm(prompt, stdin=None, stdout=None):
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    print(prompt, end="", file=stdout, flush=True)
    answer = stdin.readline()
    if not answer:
        return False
    return answer.strip().lower() in {"y", "yes"}


def confirm_replace(stdin=None, stdout=None):
    return _confirm(
        "A living setup already exists on this system. "
        "Deploy will replace it. Continue? [Y/N]: ",
        stdin=stdin,
        stdout=stdout,
    )


def confirm_purge(stdin=None, stdout=None):
    return _confirm(
        "Purge will stop/remove services and delete configs in the installation folder. "
        "This cannot be undone. Continue? [Y/N]: ",
        stdin=stdin,
        stdout=stdout,
    )


def cmd_deploy(args, run=None, stdin=None, stdout=None, deploy_main=None):
    run = _run if run is None else run
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    cwd = project_dir()
    existing = living_setup(cwd=cwd, run=run)
    if existing is None:
        print(
            "Warning: unable to determine whether a living setup exists; "
            "deploy may replace an existing setup.",
            file=sys.stderr,
        )
        if not confirm_replace(stdin=stdin, stdout=stdout):
            print("Aborted.", file=stdout)
            return 1
    elif existing:
        if not confirm_replace(stdin=stdin, stdout=stdout):
            print("Aborted.", file=stdout)
            return 1
    if deploy_main is None:
        from .deploy import main as deploy_main
    return int(deploy_main())


def _http_status(url, timeout=5):
    try:
        with urlopen(url, timeout=timeout) as response:
            return response.status, None
    except HTTPError as error:
        return error.code, None
    except (URLError, TimeoutError, ValueError) as error:
        reason = getattr(error, "reason", error)
        return None, str(reason)


def _compose_ps(cwd=None, run=None):
    run = _run if run is None else run
    cwd = project_dir() if cwd is None else cwd
    result = run(
        ["docker", "compose", "ps", "--format", "json"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    return result


def _parse_compose_ps(output):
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
            try:
                items.append(json.loads(line))
            except Exception:
                continue
        return items
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    return []


def _service_statuses(cwd=None, run=None):
    result = _compose_ps(cwd=cwd, run=run)
    if result.returncode != 0:
        return None, (result.stderr or result.stdout or "").strip()
    return _parse_compose_ps(result.stdout), None


def cmd_check(args, run=None, stdout=None):
    run = _run if run is None else run
    stdout = sys.stdout if stdout is None else stdout
    cwd = project_dir()
    ok = True

    statuses, error = _service_statuses(cwd=cwd, run=run)
    print("== docker compose services ==", file=stdout)
    if statuses is None:
        print(f"FAIL  unable to query docker compose: {error}", file=stdout)
        ok = False
        statuses = []
    else:
        by_service = {}
        for item in statuses:
            name = item.get("Service") or item.get("Name") or ""
            by_service[name] = item
        # report known services
        seen = set()
        for service in COMPOSE_SERVICES:
            item = by_service.get(service)
            if item is None:
                # try to match by container name fragment
                item = next(
                    (v for k, v in by_service.items() if service in k or k in service),
                    None,
                )
            if item is None:
                print(f"FAIL  {service}: not found", file=stdout)
                ok = False
                continue
            seen.add(item.get("Service") or item.get("Name") or service)
            state = item.get("State") or "unknown"
            health = item.get("Health") or ""
            name = item.get("Name") or service
            detail = f"state={state}"
            if health:
                detail += f" health={health}"
            service_ok = state == "running" and health in {"", "healthy"}
            label = "OK" if service_ok else "FAIL"
            if not service_ok:
                ok = False
            print(f"{label:4}  {service} ({name}): {detail}", file=stdout)
        # report any extra compose services
        for name, item in by_service.items():
            key = item.get("Service") or item.get("Name") or name
            if key in seen or name in COMPOSE_SERVICES:
                continue
            state = item.get("State") or "unknown"
            health = item.get("Health") or ""
            detail = f"state={state}" + (f" health={health}" if health else "")
            service_ok = state == "running" and health in {"", "healthy"}
            label = "OK" if service_ok else "FAIL"
            if not service_ok:
                ok = False
            print(f"{label:4}  {name}: {detail}", file=stdout)

    host = _docker_host()
    print(f"== reachability (host={host}) ==", file=stdout)
    for name, path, port in HEALTH_ENDPOINTS:
        url = f"http://{host}:{port}{path}"
        status, err = _http_status(url)
        if status is not None and 200 <= status < 500:
            # 4xx still means reachable; but for health endpoints prefer 2xx.
            if 200 <= status < 300:
                print(f"OK    {name}: {url} (HTTP {status})", file=stdout)
            else:
                print(f"FAIL  {name}: {url} (HTTP {status})", file=stdout)
                ok = False
        elif status is not None:
            print(f"FAIL  {name}: {url} (HTTP {status})", file=stdout)
            ok = False
        else:
            print(f"FAIL  {name}: {url} ({err})", file=stdout)
            ok = False

    # Also confirm gateway serves the expected model.
    models_url = f"http://{host}:8790/v1/models"
    status, err = _http_status(models_url)
    if status == 200:
        try:
            with urlopen(models_url, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
            ids = [m.get("id") for m in payload.get("data", []) if isinstance(m, dict)]
        except Exception as e:
            ids = None
            err = str(e)
        if ids and "auto" in ids:
            print(f"OK    gateway-models: auto advertised ({models_url})", file=stdout)
        else:
            print(f"FAIL  gateway-models: auto not advertised at {models_url} ({ids or err})", file=stdout)
            ok = False
    else:
        # already reported above as gateway reachability failure; don't double-count confusingly
        pass

    print("== result ==", file=stdout)
    if ok:
        print("OK    all checks passed", file=stdout)
        return 0
    print("FAIL  one or more checks failed", file=stdout)
    return 1


def cmd_stats(args, run=None, stdout=None):
    stdout = sys.stdout if stdout is None else stdout
    host = _docker_host()
    url = f"http://{host}:8790/stats"
    status, err = _http_status(url)
    if status != 200:
        detail = err if err else f"HTTP {status}"
        print(f"FAIL  stats: {url} ({detail})", file=stdout)
        return 1
    try:
        with urlopen(url, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as error:
        print(f"FAIL  stats: {url} ({error})", file=stdout)
        return 1

    print(f"== gateway stats ({url}) ==", file=stdout)
    print(f"started_at: {payload.get('started_at')}", file=stdout)
    print(f"last_used_at: {payload.get('last_used_at')}", file=stdout)
    totals = payload.get("totals") or {}
    print(
        "totals: "
        f"total={totals.get('total', 0)} "
        f"succeeded={totals.get('succeeded', 0)} "
        f"failed={totals.get('failed', 0)}",
        file=stdout,
    )
    proxies = payload.get("proxies") or {}
    if not proxies:
        print("proxies: (none)", file=stdout)
        return 0
    for provider, models in proxies.items():
        print(f"[{provider}]", file=stdout)
        if not models:
            print("  (no models)", file=stdout)
            continue
        for model in models:
            req = model.get("requests") or {}
            print(
                "  - "
                f"{model.get('model')}: "
                f"last_used_at={model.get('last_used_at')} "
                f"total={req.get('total', 0)} "
                f"succeeded={req.get('succeeded', 0)} "
                f"failed={req.get('failed', 0)}",
                file=stdout,
            )
    return 0


def cmd_logs(args, run=None):
    run = _run if run is None else run
    cwd = project_dir()
    follow = bool(getattr(args, "follow", False))
    all_services = bool(getattr(args, "all", False))
    tail = getattr(args, "tail", None)

    if all_services:
        cmd = ["docker", "compose", "logs"]
        if follow:
            cmd.append("-f")
        if tail is not None:
            cmd.extend(["--tail", str(tail)])
        result = run(cmd, cwd=cwd, check=False)
        return result.returncode

    cmd = ["docker", "logs"]
    if follow:
        cmd.append("-f")
    if tail is not None:
        cmd.extend(["--tail", str(tail)])
    cmd.append(MAIN_CONTAINER)
    result = run(cmd, cwd=cwd, check=False)
    return result.returncode


def _install_config_dir(home_dir=None):
    # Runtime install config folder created by deploy (only this folder is purged).
    home_dir = Path.home() if home_dir is None else Path(home_dir)
    return home_dir / ".config" / "model-fallback-gateway"


def _purge_targets(config_dir):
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


def cmd_purge(args, run=None, stdin=None, stdout=None, home_dir=None):
    run = _run if run is None else run
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    cwd = project_dir()
    config_dir = _install_config_dir(home_dir=home_dir)
    targets = _purge_targets(config_dir)

    print("Purge plan:", file=stdout)
    print(f"- stop/remove compose services in {cwd}", file=stdout)
    if targets:
        print(f"- delete install-folder configs in {config_dir}:", file=stdout)
        for path in targets:
            print(f"  - {path}", file=stdout)
    else:
        print(f"- no install-folder configs to delete in {config_dir}", file=stdout)

    if not confirm_purge(stdin=stdin, stdout=stdout):
        print("Aborted.", file=stdout)
        return 1

    result = run(["docker", "compose", "down", "--remove-orphans"], cwd=cwd, check=False)
    ok = result.returncode == 0
    if not ok:
        print("docker compose down failed.", file=sys.stderr)

    deleted = []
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

    for path in deleted:
        print(f"deleted {path}", file=stdout)

    if ok:
        print("Purge complete.", file=stdout)
        return 0
    print("Purge incomplete.", file=stdout)
    return 1


def build_parser():
    parser = argparse.ArgumentParser(
        prog="gateway",
        description="Deploy and manage the model-fallback-gateway.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    deploy = sub.add_parser("deploy", help="Deploy (or replace) the gateway stack.")
    deploy.set_defaults(func=cmd_deploy)

    check = sub.add_parser("check", help="Check health of the running setup.")
    check.set_defaults(func=cmd_check)

    logs = sub.add_parser("logs", help="Show service logs.")
    logs.add_argument("-a", "--all", action="store_true", help="Show logs for all services.")
    logs.add_argument("-f", "--follow", action="store_true", help="Follow log output.")
    logs.add_argument("-n", "--tail", help="Number of lines to show from the end of logs.")
    logs.set_defaults(func=cmd_logs)

    stats = sub.add_parser("stats", help="Show gateway usage stats.")
    stats.set_defaults(func=cmd_stats)

    purge = sub.add_parser(
        "purge",
        help="Stop/remove services and delete configs in the installation folder (asks for confirmation).",
    )
    purge.set_defaults(func=cmd_purge)

    return parser


def main(argv=None, run=None, stdin=None, stdout=None, deploy_main=None, home_dir=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    # pass through test hooks only where supported
    if args.command == "deploy":
        return args.func(args, run=run, stdin=stdin, stdout=stdout, deploy_main=deploy_main)
    if args.command == "check":
        return args.func(args, run=run, stdout=stdout)
    if args.command == "stats":
        return args.func(args, run=run, stdout=stdout)
    if args.command == "purge":
        return args.func(args, run=run, stdin=stdin, stdout=stdout, home_dir=home_dir)
    return args.func(args, run=run)

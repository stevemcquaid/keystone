"""Read-only checks for the local daemon and its configured dependencies."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shlex
import socket
import ssl
import struct
import subprocess
import sys
import time
from collections.abc import Mapping
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit
from urllib.request import urlopen

import yaml

from . import hw_probe
from .acceleration import acceleration_diagnostics
from .config import Config, load_config
from .control import ControlService
from .homebrew import resolve_tool
from .macos_cli import default_config_path
from .macos_postgres import PG_ADMIN_URL, PG_EXTENSIONS, PG_PORT, PG_SOCKET
from .ort_runtime import available_providers
from .pg_forward import ForwardConfig


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


def ollama_reachable(base_url: str) -> bool:
    try:
        if urlsplit(base_url).scheme not in {"http", "https"}:
            return False
        with urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=2) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False


def _postgres_tls(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2) as sock:
            sock.sendall(struct.pack("!II", 8, 80877103))  # PostgreSQL SSLRequest
            if sock.recv(1) != b"S":
                return False
            ctx = ssl.create_default_context()
            # Setups use a self-signed certificate. This probe measures TLS availability.
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            with ctx.wrap_socket(sock, server_hostname=host) as tls:
                return tls.version() in {"TLSv1.2", "TLSv1.3"}
    except OSError:
        return False


def _postgres_accepting(host: str, port: int) -> bool:
    """Whether the server accepts sessions. It still completes TLS while starting up."""
    return _probe_process(["pg_isready", "-q", "-h", host, "-p", str(port), "-t", "2"]) is not None


def _probe_process(
    argv: list[str], *, stdin: str | None = None, env=None, stderr: list[str] | None = None
) -> str | None:
    try:
        result = subprocess.run(
            argv, input=stdin, env=env, capture_output=True, text=True, timeout=8
        )
        if result.returncode == 0:
            return result.stdout.strip()
        if stderr is not None:
            stderr.append(result.stderr)
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _parse_pg_port(raw: str | None) -> int:
    if not raw:
        return PG_PORT
    value = raw.split(",", 1)[0].strip()
    if not value:
        return PG_PORT
    port = int(value)
    if not 1 <= port <= 65535:
        raise ValueError(f"Invalid PostgreSQL port: {raw!r}")
    return port


def _first_tcp_host(raw: str | None) -> str | None:
    if not raw:
        return None
    for candidate in raw.split(","):
        host = candidate.strip()
        if host and not host.startswith("/"):
            return host
    return None


def _postgres_tcp_target(dsn: str) -> tuple[str, int]:
    """Resolve the TCP host and port for libpq URIs and keyword/value connection strings."""
    cleaned = dsn.strip()
    if not cleaned:
        return "127.0.0.1", PG_PORT
    if "://" in cleaned:
        endpoint = urlsplit(cleaned)
        params = parse_qs(endpoint.query, keep_blank_values=False)
        host = endpoint.hostname
        if not host or host.startswith("/"):
            host = (
                _first_tcp_host(params.get("hostaddr", [""])[0])
                or _first_tcp_host(params.get("host", [""])[0])
                or "127.0.0.1"
            )
        port = endpoint.port if endpoint.port is not None else _parse_pg_port(params.get("port", [""])[0])
        return host, port

    params_kv: dict[str, str] = {}
    for token in shlex.split(cleaned):
        key, sep, value = token.partition("=")
        if sep:
            params_kv[key.strip().lower()] = value.strip()
    host = (
        _first_tcp_host(params_kv.get("hostaddr"))
        or _first_tcp_host(params_kv.get("host"))
        or "127.0.0.1"
    )
    port = _parse_pg_port(params_kv.get("port"))
    return host, port


def _postgres_checks(cfg: Config, psql: str) -> tuple[bool, bool, bool]:
    dsn = cfg.device.postgres_admin_url
    # The server advertised to Protect is local except when a TCP admin URL is
    # configured (for example a sidecar). Unix-socket setups still need TCP TLS.
    host, port = _postgres_tcp_target(dsn)
    tls = _postgres_tls(host, port)
    role, extensions = _postgres_permissions(dsn, psql)
    return tls, role, extensions


# psql prints connection warnings, such as a collation version mismatch, before the error.
_PSQL_ERROR_LINE = re.compile(r"\b(?:ERROR|FATAL|PANIC):|^psql: error:|^\\connect:")


def _postgres_error_detail(stderr: list[str], env: Mapping[str, str] | None) -> str:
    if not stderr:
        return ""
    lines = stderr[0].splitlines()
    start = next((i for i, line in enumerate(lines) if _PSQL_ERROR_LINE.search(line)), 0)
    reason = "\n".join(lines[start:]).removeprefix("psql: error: ")
    password = (os.environ if env is None else env).get("PGPASSWORD")
    if password:
        reason = reason.replace(password, "<redacted>")
    reason = " ".join(reason.split())
    if len(reason) > 300:
        reason = reason[:297] + "..."
    return f" PostgreSQL said: {reason}" if reason else ""


def _postgres_permissions(
    dsn: str, psql: str, *, errors: dict[str, str] | None = None
) -> tuple[bool, bool]:
    argv, env = ControlService._build_psql_command(dsn, psql)
    # Probe the SET ROLE password-rotation path first, then the direct ALTER ROLE
    # fallback that installs created before the SET-only migration still use.
    rotation_stderr: list[str] = []
    role = _probe_process(
        argv,
        env=env,
        stderr=rotation_stderr,
        stdin=(
            'BEGIN; SET ROLE "unifi-protect"; '
            "ALTER ROLE \"unifi-protect\" WITH PASSWORD 'keystone-doctor-probe'; "
            'RESET ROLE; ROLLBACK;\n'
        ),
    ) is not None
    if not role:
        role = _probe_process(
            argv, env=env, stdin='BEGIN; ALTER ROLE "unifi-protect" LOGIN; ROLLBACK;\n'
        ) is not None
    if not role and errors is not None:
        errors["rotation"] = _postgres_error_detail(rotation_stderr, env)

    # The Homebrew peer role may connect only to postgres. Inspect the database
    # using the original cluster owner, without granting the rotation role more access.
    pg_sql = f"SELECT count(*) FROM pg_extension WHERE extname IN ({PG_EXTENSIONS});"
    if sys.platform == "darwin" and dsn == PG_ADMIN_URL:
        pg_argv = [psql, "-XwqAt", "-h", PG_SOCKET, "-p", str(PG_PORT), "-d", "unifi-protect"]
        env = {key: val for key, val in os.environ.items() if not key.startswith("PG")}
    else:
        pg_argv = argv
        pg_sql = '\\connect unifi-protect\n\\pset tuples_only on\n\\pset format unaligned\n' + pg_sql
    extensions_stderr: list[str] = []
    extensions = _probe_process(pg_argv, stdin=pg_sql, env=env, stderr=extensions_stderr) == "3"
    if not extensions and errors is not None:
        errors["extensions"] = _postgres_error_detail(extensions_stderr, env)
    return role, extensions


def external_postgres_url(env: Mapping[str, str]) -> str:
    """Return keystone-aio's admin URL for an external server. psql reads the password from PGPASSWORD."""
    upstream = ForwardConfig.from_env(env).upstream
    user = quote(env.get("KEYSTONE_POSTGRES_USER") or "keystone", safe="")
    return f"postgresql://{user}@{upstream}/postgres?sslmode=require"


def external_postgres_admin_url(env: Mapping[str, str]) -> str:
    """Validate the AIO external PostgreSQL settings and return Keystone's admin URL."""
    print(f"Using external PostgreSQL at {ForwardConfig.from_env(env).upstream}.", file=sys.stderr)
    dsn = external_postgres_url(env)
    check_external_postgres(dsn)
    return dsn


def check_external_postgres(dsn: str) -> None:
    """Validate an AIO upstream, allowing startup if it is not accepting sessions yet."""
    host, port = _postgres_tcp_target(dsn)
    for attempt in range(10):
        if attempt:
            time.sleep(1)
        if _postgres_accepting(host, port):
            break
    else:
        print(
            "ERROR: External PostgreSQL is not accepting connections after 10 attempts. "
            "Starting Keystone anyway. Password sync will retry.",
            file=sys.stderr,
        )
        return
    if not _postgres_tls(host, port):
        raise ValueError("External PostgreSQL needs TLS 1.2 or newer. Enable ssl = on and configure a certificate.")

    errors: dict[str, str] = {}
    role, extensions = _postgres_permissions(dsn, "psql", errors=errors)
    if not role:
        raise ValueError(
            'The external PostgreSQL login could not rotate the "unifi-protect" password. '
            "Check KEYSTONE_POSTGRES_USER, KEYSTONE_POSTGRES_PASSWORD and access to the postgres database, "
            "then apply docker/init-protect-db.sql as a superuser."
            + errors.get("rotation", "")
        )
    if not extensions:
        raise ValueError(
            'The "unifi-protect" database must be accessible to KEYSTONE_POSTGRES_USER and have '
            "vector, pg_trgm and intarray. Check CONNECT privileges and pg_hba.conf, "
            "then apply docker/init-protect-db.sql."
            + errors.get("extensions", "")
        )


def _decode_proc_ip(hex_ip: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        if len(hex_ip) == 8:
            return ipaddress.IPv4Address(struct.pack("=I", int(hex_ip, 16)))
        if len(hex_ip) == 32:
            raw = b"".join(struct.pack("=I", int(hex_ip[i : i + 8], 16)) for i in range(0, 32, 8))
            addr = ipaddress.IPv6Address(raw)
            return addr.ipv4_mapped or addr
    except ValueError:
        return None
    return None


def _linux_tcp_port_in_use(
    host: str,
    port: int,
    *,
    proc_files: tuple[Path, ...] = (Path("/proc/net/tcp"), Path("/proc/net/tcp6")),
) -> bool:
    try:
        target = ipaddress.ip_address((host or "0.0.0.0").strip())
        if isinstance(target, ipaddress.IPv6Address) and target.ipv4_mapped is not None:
            target = target.ipv4_mapped
    except ValueError:
        target = ipaddress.IPv4Address("0.0.0.0")
    target_hex = f"{port:04X}"
    for proc_file in proc_files:
        try:
            lines = proc_file.read_text(encoding="ascii").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 4 or parts[3].upper() != "0A":
                continue
            hex_ip, sep, hex_port = parts[1].rpartition(":")
            if not sep or hex_port.upper() != target_hex:
                continue
            listener = _decode_proc_ip(hex_ip)
            if listener is None:
                continue
            if target.is_unspecified or listener.is_unspecified or listener == target:
                return True
    return False


def _listener(label: str, host: str, port: int, kind: socket.SocketKind) -> None:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, kind) as sock:
        try:
            sock.bind((host or "0.0.0.0", port))
            status = "available"
        except PermissionError:
            if (
                kind == socket.SOCK_STREAM
                and sys.platform.startswith("linux")
                and _linux_tcp_port_in_use(host, port)
            ):
                status = "already in use on this host"
            elif sys.platform == "darwin":
                status = "requires a privileged listener (use launchd for AI Port on macOS)"
            else:
                status = "requires CAP_NET_BIND_SERVICE or root"
        except OSError as exc:
            status = f"unavailable ({exc.strerror})"
    print(f"INFO  {label} on port {port}: {status}")


def _report_discovery(cfg: Config) -> None:
    if not cfg.web.enabled:
        print("INFO  Discovery counters unavailable (dashboard disabled)")
        return
    host = {"0.0.0.0": "127.0.0.1", "::": "::1", "": "127.0.0.1"}.get(
        cfg.web.bind_host, cfg.web.bind_host
    )
    try:
        with closing(HTTPConnection(host, cfg.web.port, timeout=2)) as conn:
            conn.request("GET", "/api/status")
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError
            status = json.load(response)
            stats = status["discovery"]
            received = stats["datagramsReceived"]
            replies = stats["replyAttempts"]
            errors = stats["socketErrors"]
            announces = stats.get("unicastAnnounces", 0)
            if not all(type(n) is int and n >= 0 for n in (received, replies, errors, announces)):
                raise ValueError
            devices = [d for d in (status.get("control") or {}, status.get("aiport") or {}) if d.get("enabled")]
            adopted = bool(devices) and all(d.get("adopted") is True for d in devices)
    except (OSError, HTTPException, AttributeError, KeyError, TypeError, ValueError):
        print("INFO  Discovery counters unavailable from the running daemon")
        return

    quiet = replies == 0 and announces == 0
    level = "WARN" if (quiet and not adopted) or errors else "INFO"
    print(
        f"{level}  UDP discovery since startup: {received} datagrams received, "
        f"{replies} reply attempts, {announces} direct unicast announces submitted, {errors} socket errors"
    )
    if quiet and adopted:
        print("      Every Keystone device is adopted; Protect reaches them directly without UDP discovery.")
    elif quiet:
        print(f"      Open UniFi Devices in Protect and check for probes on UDP {cfg.device.discovery_port}.")
        if sys.platform == "darwin" and cfg.device.enabled:
            print("      With brew services, check Local Network access for Python or switch to "
                  "system services with sudo keystone macos install-daemons.")


def _report_acceleration(cfg: Config) -> None:
    report = acceleration_diagnostics(cfg.acceleration, cfg.ffmpeg_path)
    hardware = report["hardware"]
    print(
        "INFO  Hardware acceleration"
        if cfg.acceleration.enabled
        else "INFO  Hardware acceleration: disabled (acceleration.enabled=false)"
    )
    if sys.platform == "linux" and not hardware["renderNodes"]:
        print("INFO  No /dev/dri render nodes detected")
    for node in hardware["renderNodes"]:
        gpu = " ".join(filter(None, (node["vendor"], node["deviceId"]))) or "unknown GPU"
        access = "read/write" if node["accessible"] else "read/write unavailable"
        print(f"INFO  {gpu} at {node['path']} ({access}, GID {node['gid']})")
    for path in hardware["gpuDeviceFiles"]:
        device = Path(path)
        permissions = hw_probe.probe_device_access(device)
        if permissions is None:
            continue
        vendor = "AMD ROCm" if device == hw_probe.KFD_DEVICE else "NVIDIA"
        access = "read/write" if permissions.accessible else "read/write unavailable"
        print(f"INFO  {vendor} device detected at {path} ({access}, GID {permissions.gid})")
    video = hardware["videoDecode"]
    if video["ready"]:
        backend = "VA-API" if video["backend"] == "vaapi" else "VideoToolbox"
        target = f" on {video['device']}" if video["device"] else ""
        print(f"INFO  Video decode: {backend} available{target}")
    else:
        print(f"INFO  Video decode: software (ffmpeg_hwaccel={cfg.acceleration.ffmpeg_hwaccel})")
    print(f"INFO  ONNX Runtime providers: {', '.join(available_providers()) or 'unavailable'}")
    if not cfg.acceleration.enabled:
        print("INFO  OpenVINO devices: skipped (acceleration disabled)")
    elif cfg.acceleration.provider not in {"auto", "openvino"}:
        print(f"INFO  OpenVINO devices: skipped (provider={cfg.acceleration.provider})")
    else:
        devices = ", ".join(f"{dev['id']} ({dev['name']})" for dev in report["openvinoDevices"])
        print(f"INFO  OpenVINO devices: {devices or 'none detected'}")
    for hint in report["diagnostics"]:
        print(f"WARN  {hint}")
    _report_coral(cfg)


def _report_coral(cfg: Config) -> None:
    from .aiport_coral import coral_runtime_available

    devices = hw_probe.probe_coral_devices()
    if devices:
        print(f"INFO  Coral Edge TPU: {', '.join(devices)}")
    if cfg.aiport.detector_backend != "coral":
        return
    if not coral_runtime_available():
        print("WARN  aiport.detector_backend is coral but no TensorFlow Lite runtime is installed "
              "(pip install 'keystone[coral]')")
    if not devices:
        print("WARN  aiport.detector_backend is coral but no Edge TPU was detected; "
              f"detection falls back to {cfg.aiport.detector_variant} on ONNX Runtime")


def command(path: str | None) -> int:
    try:
        cfg = load_config(default_config_path(path))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"doctor: {exc}", file=sys.stderr)
        return 1

    results: list[bool] = []

    def check(label: str, ok: bool) -> None:
        print(f"{'OK' if ok else 'FAIL':4}  {label}")
        results.append(ok)

    check("FFmpeg executable", _probe_process([cfg.ffmpeg_path, "-version"]) is not None)
    _report_acceleration(cfg)
    if cfg.device.enabled:
        if cfg.device.sync_postgres_password:
            psql = cfg.device.psql_path or resolve_tool("psql") or "psql"
            if _probe_process([psql, "--version"]) is not None:
                check("psql executable", True)
                try:
                    if os.environ.get("KEYSTONE_POSTGRES_HOST"):
                        # keystone-aio external mode passes this URL and password to the daemon only.
                        cfg.device.postgres_admin_url = external_postgres_url(os.environ)
                        os.environ.setdefault("PGPASSWORD", os.environ.get("KEYSTONE_POSTGRES_PASSWORD", ""))
                    tls, role, extensions = _postgres_checks(cfg, psql)
                except ValueError:
                    tls, role, extensions = False, False, False
                check("PostgreSQL supports TLS 1.2 or newer", tls)
                check("PostgreSQL can rotate the Protect login (rolled back)", role)
                check("PostgreSQL database has vector, pg_trgm and intarray", extensions)
            else:
                check("psql executable", False)
        else:
            print("INFO  PostgreSQL password sync disabled")
    else:
        print("INFO  AI Key disabled (AI-Port-only mode)")
    ports = [cfg.controller.control_port, cfg.controller.media_port]
    if cfg.device.enabled and cfg.embeddings.enabled:
        ports.insert(1, cfg.controller.search_port)
    for port in dict.fromkeys(ports):
        check(f"Protect {cfg.controller.host}:{port}", _tcp_open(cfg.controller.host, port))
    if cfg.device.enabled and cfg.vision.provider.lower() == "ollama":
        check("Ollama API", ollama_reachable(cfg.vision.base_url))
    if cfg.device.enabled:
        _listener("AI Key TCP", cfg.device.bind_host, cfg.device.mgmt_port, socket.SOCK_STREAM)
    if cfg.aiport.enabled:
        _listener("AI Port TCP", cfg.effective_aiport_bind_host, cfg.aiport.mgmt_port, socket.SOCK_STREAM)
        if cfg.aiport.mgmt_port != 443:
            print(
                f"WARN  AI Port mgmt_port is {cfg.aiport.mgmt_port} "
                "(UniFi Protect hardcodes TCP 443 for adoption unless redirected)"
            )
    if cfg.device.discovery_enabled:
        _listener("Discovery UDP", "0.0.0.0", cfg.device.discovery_port, socket.SOCK_DGRAM)
        _report_discovery(cfg)
    if cfg.web.enabled:
        _listener("Dashboard TCP", cfg.web.bind_host, cfg.web.port, socket.SOCK_STREAM)
    if sys.platform == "darwin":
        from .macos_cli import PMSET

        power = _probe_process([PMSET, "-g", "custom"])
        print("INFO  macOS power settings")
        print(power or "Unavailable")
        for option in ("--getglobalstate", "--getblockall"):
            firewall = _probe_process(["/usr/libexec/ApplicationFirewall/socketfilterfw", option])
            print(f"INFO  macOS firewall: {firewall or 'status unavailable'}")
    return 0 if all(results) else 1

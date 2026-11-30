"""Pure-stdlib client for the Mena external optimizer bridge (`mena extopt`).

Implements a compact, zero-dependency, single-line JSON-over-socket RPC client
supporting Unix domain sockets (`unix:/path/to.sock`) and localhost TCP
(`tcp:127.0.0.1:PORT`).

This module MUST NOT import `torch`, `numpy`, `ase`, or any other non-stdlib
package so it can be executed with `python -S` or `python -m mena_app.extopt_client`
at minimal startup latency.

Copyright 2026 Mena-Lab contributors. Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any

ENDPOINT_ENV = "MENA_EXTOPT_ENDPOINT"
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024


def parse_endpoint(endpoint: str, *, allow_port_zero: bool = False) -> tuple[str, Any]:
    """Parse `'unix:/path/to.sock'` or `'tcp:host:port'` into `(kind, address)`."""
    ep = str(endpoint or "").strip()
    if not ep:
        raise ValueError(f"Empty extopt endpoint; pass --endpoint or set {ENDPOINT_ENV}.")
    if ep.startswith("unix:"):
        sock_path = ep[5:].strip()
        if not sock_path:
            raise ValueError(f"Invalid Unix socket endpoint {ep!r}: missing socket path.")
        return "unix", sock_path
    if ep.startswith("tcp:"):
        addr = ep[4:].strip()
        if ":" not in addr:
            raise ValueError(f"Invalid TCP endpoint {ep!r}; expected 'tcp:HOST:PORT'.")
        if addr.startswith("["):
            end_bracket = addr.find("]")
            if end_bracket < 0 or end_bracket + 1 >= len(addr) or addr[end_bracket + 1] != ":":
                raise ValueError(f"Invalid IPv6 TCP endpoint {ep!r}; expected 'tcp:[HOST]:PORT'.")
            host = addr[1:end_bracket]
            port_s = addr[end_bracket + 2 :]
        else:
            host, port_s = addr.rsplit(":", 1)
        if not host:
            raise ValueError(f"Invalid TCP endpoint {ep!r}: missing host.")
        try:
            port = int(port_s)
        except ValueError as exc:
            raise ValueError(f"Invalid TCP port in endpoint {ep!r}.") from exc
        lo = 0 if allow_port_zero else 1
        if not (lo <= port <= 65535):
            raise ValueError(f"TCP port out of range ({lo}..65535) in endpoint {ep!r}.")
        return "tcp", (host, port)
    if ep.startswith(("/", "./", "../")):
        return "unix", ep
    raise ValueError(f"Unsupported endpoint {ep!r}; expected 'unix:/path/to.sock' or 'tcp:127.0.0.1:PORT'.")


def _connect(endpoint: str, timeout: float) -> socket.socket:
    kind, addr = parse_endpoint(endpoint)
    if kind == "unix":
        if not hasattr(socket, "AF_UNIX"):
            raise OSError("Unix domain sockets are not supported on this platform; use a 'tcp:127.0.0.1:PORT' endpoint.")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            sock.connect(addr)
        except Exception:
            sock.close()
            raise
        return sock

    host, port = addr
    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    sock.settimeout(timeout)
    return sock


def call_extopt_endpoint(endpoint: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    """Send a single-line JSON request to a running `ExtOptServer` and return its JSON reply."""
    wire = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    with _connect(endpoint, timeout=float(timeout)) as sock:
        sock.sendall(wire)
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if b"\n" in chunk:
                break
            if total > _MAX_RESPONSE_BYTES:
                raise RuntimeError(f"Response from {endpoint!r} exceeded {_MAX_RESPONSE_BYTES} bytes.")
    raw = b"".join(chunks).split(b"\n", 1)[0].strip()
    if not raw:
        raise RuntimeError(f"Empty response from extopt server at {endpoint!r}.")
    try:
        resp = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"Invalid JSON response from extopt server at {endpoint!r}: {exc}") from exc
    if not isinstance(resp, dict):
        raise RuntimeError(f"Expected JSON object from extopt server at {endpoint!r}, got {type(resp).__name__}.")
    return resp


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mena-extopt-client",
        description="Send an ORCA !ExtOpt request (.extinp.tmp) to a running `mena extopt serve` server.",
    )
    ap.add_argument("extinp", nargs="?", help="Path to the ORCA .extinp.tmp input file.")
    ap.add_argument("--endpoint", default=None, help=f"Server endpoint (default: ${ENDPOINT_ENV}).")
    ap.add_argument("--timeout", type=float, default=300.0, help="Socket timeout in seconds (default: 300).")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--ping", action="store_true", help="Ping the server and print JSON response.")
    grp.add_argument("--stats", action="store_true", help="Fetch server statistics as JSON.")
    grp.add_argument("--shutdown", action="store_true", help="Request clean server shutdown.")
    return ap


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m mena_app.extopt_client <extinp.tmp>`."""
    ap = _build_arg_parser()
    ns = ap.parse_args(argv)

    endpoint = (ns.endpoint or os.environ.get(ENDPOINT_ENV, "")).strip()
    if not endpoint:
        print(
            f"mena-extopt-client: no endpoint specified (pass --endpoint or set {ENDPOINT_ENV}).",
            file=sys.stderr,
        )
        return 2

    if ns.ping:
        payload: dict[str, Any] = {"cmd": "ping"}
        is_cmd = True
    elif ns.stats:
        payload = {"cmd": "stats"}
        is_cmd = True
    elif ns.shutdown:
        payload = {"cmd": "shutdown"}
        is_cmd = True
    else:
        if not ns.extinp:
            print("mena-extopt-client: missing <extinp.tmp> argument.", file=sys.stderr)
            return 2
        abs_extinp = str(Path(ns.extinp).expanduser().resolve(strict=False))
        payload = {"extinp": abs_extinp}
        is_cmd = False

    try:
        resp = call_extopt_endpoint(endpoint, payload, timeout=ns.timeout)
    except (OSError, ValueError, RuntimeError) as exc:
        print(
            f"mena-extopt-client: failed to reach extopt server at {endpoint!r}: {exc} "
            "(is `mena extopt serve` running?)",
            file=sys.stderr,
        )
        return 1

    if is_cmd:
        print(json.dumps(resp, separators=(",", ":")))
    if resp.get("ok"):
        return 0
    err = resp.get("error", "unknown server error")
    print(f"mena-extopt-client: server error: {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())

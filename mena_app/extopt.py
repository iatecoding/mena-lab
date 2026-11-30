"""Clean-room external energy/gradient bridge (`mena extopt`) for ORCA `!ExtOpt`.

Implements the publicly documented plain-text ORCA `!ExtOpt` file exchange protocol
(`*.extinp.tmp` + `*.xyz` -> `*.engrad`) backed by a persistent warm inference server
with dynamic micro-batching across concurrent walkers (e.g. `PALn` GOAT conformer
searches).

Zero non-stdlib dependencies at import time: `torch`, `numpy`, and `ase` are imported
lazily only when the server actually evaluates structures.

Copyright 2026 Mena-Lab contributors. Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import inspect
import json
import math
import os
import queue
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from mena_app import extopt_c, extopt_client

# Exact CODATA conversion constants (eV <-> Hartree, Angstrom <-> Bohr).
HARTREE_EV = 27.211386245988
BOHR_ANG = 0.529177210903
GRAD_EV_A_TO_HA_BOHR = BOHR_ANG / HARTREE_EV

NON_AFFILIATION_NOTICE = (
    "Mena-Lab is an independent project and is not affiliated with or endorsed by "
    "FAccTs GmbH or the ORCA developers; users must install ORCA separately under its own license."
)
SCOPE_NOTICE = (
    "Scope (v1): gas-phase exact conservative energy + gradient only (no external point charges or implicit solvent). "
    "Best for organic, drug-like, and biomolecular conformers; use caution on transition metals or bond-breaking reactions."
)

_MAX_REQUEST_BYTES = 1024 * 1024


def engrad_path_for(extinp_path: str | Path) -> Path:
    """Derive the ORCA `.engrad` output path from an `.extinp.tmp` input path."""
    p = Path(extinp_path)
    name = p.name
    if name.endswith(".extinp.tmp"):
        stem = name[: -len(".extinp.tmp")]
    elif name.endswith(".extinp"):
        stem = name[: -len(".extinp")]
    elif name.endswith(".tmp"):
        stem = name[: -len(".tmp")]
    else:
        stem = p.stem
    return p.parent / f"{stem}.engrad"


def parse_extinp(path: str | Path) -> dict[str, Any]:
    """Parse an ORCA `!ExtOpt` plain-text `<stem>.extinp.tmp` file.

    Format (comments starting with `#` and blank lines are stripped):
      Line 1: XYZ filename (relative paths resolve against the `.extinp.tmp` directory)
      Line 2: total molecular charge (int)
      Line 3: spin multiplicity 2S+1 (int >= 1)
      Line 4: number of CPU cores requested by ORCA (int >= 0)
      Line 5: do_gradient flag (0 = energy only, 1 = energy + gradient)
      Line 6 (optional): external point-charge filename (rejected explicitly in v1)
    """
    p = Path(path).expanduser().resolve()
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Cannot read extinp file {p}: {exc}") from exc

    lines: list[str] = []
    for raw in text.splitlines():
        cleaned = raw.split("#", 1)[0].strip()
        if cleaned:
            lines.append(cleaned)

    if len(lines) < 5:
        raise ValueError(
            f"Invalid extinp file {p}: expected at least 5 non-empty lines "
            f"(xyz_file, charge, multiplicity, ncores, do_gradient), found {len(lines)}."
        )

    xyz_file = lines[0]
    xyz_raw = Path(xyz_file)
    xyz_path = xyz_raw if xyz_raw.is_absolute() else (p.parent / xyz_raw).resolve()

    try:
        charge = int(lines[1])
    except ValueError as exc:
        raise ValueError(f"Invalid charge on line 2 of {p}: {lines[1]!r} (expected integer).") from exc

    try:
        multiplicity = int(lines[2])
    except ValueError as exc:
        raise ValueError(f"Invalid spin multiplicity on line 3 of {p}: {lines[2]!r} (expected integer >= 1).") from exc
    if multiplicity < 1:
        raise ValueError(f"Invalid spin multiplicity {multiplicity} in {p}: must be >= 1 (2S+1).")

    try:
        ncores = int(lines[3])
    except ValueError as exc:
        raise ValueError(f"Invalid ncores on line 4 of {p}: {lines[3]!r} (expected integer).") from exc
    if ncores < 0:
        raise ValueError(f"Invalid ncores {ncores} in {p}: must be >= 0.")

    try:
        do_grad_int = int(lines[4])
    except ValueError as exc:
        raise ValueError(f"Invalid do_gradient flag on line 5 of {p}: {lines[4]!r} (expected 0 or 1).") from exc
    if do_grad_int not in (0, 1):
        raise ValueError(f"Invalid do_gradient flag {do_grad_int} in {p}: expected 0 or 1.")

    if len(lines) >= 6 and lines[5]:
        raise ValueError(
            f"External point charges ({lines[5]!r} on line 6 of {p.name}) are not supported by "
            "mena extopt in v1 (gas-phase only). Remove external point-charge embedding before running."
        )

    return {
        "extinp_path": p,
        "xyz_file": xyz_file,
        "xyz_path": xyz_path,
        "engrad_path": engrad_path_for(p),
        "charge": charge,
        "multiplicity": multiplicity,
        "ncores": ncores,
        "do_gradient": bool(do_grad_int),
    }


def read_xyz_to_atoms(xyz_path: str | Path, *, charge: int = 0, multiplicity: int = 1):
    """Read a plain XYZ file into an ASE `Atoms` object (lazy-imports `ase` + `numpy`)."""
    import numpy as np
    from ase import Atoms
    from ase.data import atomic_numbers, chemical_symbols

    p = Path(xyz_path)
    try:
        raw_lines = p.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read XYZ file {p}: {exc}") from exc

    if len(raw_lines) < 2:
        raise ValueError(f"Invalid XYZ file {p}: fewer than 2 lines.")
    try:
        n_atoms = int(raw_lines[0].strip().split()[0])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Invalid atom count on line 1 of XYZ file {p}: {raw_lines[0]!r}.") from exc
    if n_atoms < 1:
        raise ValueError(f"Invalid atom count {n_atoms} in XYZ file {p}: must be >= 1.")

    coord_lines = raw_lines[2 : 2 + n_atoms]
    if len(coord_lines) < n_atoms:
        raise ValueError(f"XYZ file {p} declares {n_atoms} atoms, but only {len(coord_lines)} coordinate lines follow.")

    numbers = np.empty(n_atoms, dtype=np.int64)
    positions = np.empty((n_atoms, 3), dtype=np.float64)
    max_z = len(chemical_symbols) - 1

    for i, line in enumerate(coord_lines):
        toks = line.split()
        if len(toks) < 4:
            raise ValueError(f"Malformed coordinate line {i + 3} in {p}: {line!r}.")
        sym = toks[0]
        if sym.isdigit():
            z = int(sym)
            if not (1 <= z <= max_z):
                raise ValueError(f"Atomic number out of range ({z}) on line {i + 3} of {p}.")
        else:
            norm = sym[0].upper() + sym[1:].lower()
            z = atomic_numbers.get(norm, 0)
            if z <= 0:
                raise ValueError(f"Unknown element symbol {sym!r} on line {i + 3} of {p}.")
        try:
            x, y, zc = float(toks[1]), float(toks[2]), float(toks[3])
        except ValueError as exc:
            raise ValueError(f"Invalid coordinates on line {i + 3} of {p}: {line!r}.") from exc
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(zc)):
            raise ValueError(f"Non-finite coordinates on line {i + 3} of {p}.")
        numbers[i] = z
        positions[i, 0] = x
        positions[i, 1] = y
        positions[i, 2] = zc

    atoms = Atoms(numbers=numbers, positions=positions, pbc=False)
    atoms.info["charge"] = int(charge)
    atoms.info["spin"] = int(multiplicity)
    return atoms


def write_engrad(
    path: str | Path,
    n_atoms: int,
    energy_eV: float,
    forces_eV_A: Any = None,
) -> Path:
    """Write an ORCA `.engrad` file atomically in Hartree and Hartree/bohr.

    Note the sign convention: ORCA expects the *gradient* `dE/dR` in Eh/bohr,
    which is the NEGATIVE of ASE's force `F = -dE/dR` (eV/Angstrom):
        grad_Ha_Bohr = (-F_eV_A) * (BOHR_ANG / HARTREE_EV).

    When `forces_eV_A is None` (`do_gradient == 0`), only the atom count and total
    energy sections are written.
    """
    n = int(n_atoms)
    if n < 1:
        raise ValueError(f"n_atoms must be >= 1, got {n}.")
    e_ev = float(energy_eV)
    if not math.isfinite(e_ev):
        raise ValueError(f"Non-finite energy_eV: {e_ev!r}.")
    e_ha = e_ev / HARTREE_EV

    out_lines = [
        "#",
        "# Number of atoms",
        "#",
        f"{n}",
        "#",
        "# The current total energy in Eh",
        "#",
        f"{e_ha:.12f}",
    ]

    if forces_eV_A is not None:
        rows = list(forces_eV_A)
        if len(rows) != n:
            raise ValueError(f"forces_eV_A has {len(rows)} rows, expected {n_atoms}.")
        out_lines.extend([
            "#",
            "# The current gradient in Eh/bohr",
            "#",
        ])
        scale = -GRAD_EV_A_TO_HA_BOHR
        for idx, row in enumerate(rows):
            if len(row) != 3:
                raise ValueError(f"forces_eV_A[{idx}] has length {len(row)}, expected 3.")
            fx, fy, fz = float(row[0]), float(row[1]), float(row[2])
            if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
                raise ValueError(f"Non-finite force on atom {idx}.")
            out_lines.append(f"{fx * scale:.12f}")
            out_lines.append(f"{fy * scale:.12f}")
            out_lines.append(f"{fz * scale:.12f}")

    text = "\n".join(out_lines) + "\n"
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return out_path


def _build_calculator(
    *,
    model: str = "auto",
    lot: str = "auto",
    device: str = "auto",
    dtype: str = "float32",
    precision: str = "auto",
):
    """Lazily construct a Mena ASE calculator optimized for gas-phase molecules."""
    from mena_app.python_api import calculator

    return calculator(
        model=model,
        device=device,
        dtype=dtype,
        lot=lot,
        precision=precision,
        domain="molecule",
    )


class _PendingItem:
    __slots__ = ("parsed", "atoms", "do_gradient", "enqueued_at", "done", "result", "error")

    def __init__(self, parsed: dict[str, Any], atoms: Any) -> None:
        self.parsed = parsed
        self.atoms = atoms
        self.do_gradient = bool(parsed["do_gradient"])
        self.enqueued_at = time.perf_counter()
        self.done = threading.Event()
        self.result: dict[str, Any] | None = None
        self.error: str | None = None


def _default_unix_socket_dir() -> Path:
    """Create a private temporary directory with a short path safe for macOS 104-byte sun_path."""
    td = Path(tempfile.mkdtemp(prefix="mena-extopt-"))
    if len(str(td / "s.sock").encode("utf-8")) < 96:
        return td
    shutil.rmtree(td, ignore_errors=True)
    return Path(tempfile.mkdtemp(prefix="mena-extopt-", dir="/tmp"))


def _read_request_line(conn: socket.socket) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = conn.recv(4096)
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if b"\n" in chunk:
            break
        if total > _MAX_REQUEST_BYTES:
            raise ValueError(f"Request exceeded {_MAX_REQUEST_BYTES} bytes.")
    return b"".join(chunks).split(b"\n", 1)[0].strip()


class ExtOptServer:
    """Persistent warm server handling ORCA `!ExtOpt` evaluations with dynamic micro-batching."""

    def __init__(
        self,
        *,
        calc: Any = None,
        model: str = "auto",
        lot: str = "auto",
        device: str = "auto",
        dtype: str = "float32",
        precision: str = "auto",
        endpoint: str | None = None,
        socket_path: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        batch_window_ms: float = 2.0,
        max_batch: int = 64,
        max_atoms: int = 4096,
    ) -> None:
        self._calc = calc
        self._model = model
        self._lot = lot
        self._device = device
        self._dtype = dtype
        self._precision = precision

        if batch_window_ms < 0:
            raise ValueError(f"batch_window_ms must be >= 0, got {batch_window_ms}.")
        if max_batch < 1:
            raise ValueError(f"max_batch must be >= 1, got {max_batch}.")
        self.batch_window_ms = float(batch_window_ms)
        self.max_batch = int(max_batch)
        self.max_atoms = int(max_atoms)

        self._requested_endpoint = endpoint
        self._requested_socket_path = Path(socket_path).expanduser().resolve() if socket_path is not None else None
        self._requested_host = str(host)
        self._requested_port = int(port) if port is not None else None

        self.endpoint: str = ""
        self._sock: socket.socket | None = None
        self._owned_unix_sock: Path | None = None
        self._owned_temp_dir: Path | None = None

        self._queue: queue.Queue[_PendingItem | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._started = False
        self._lock = threading.Lock()
        self._accept_thread: threading.Thread | None = None
        self._infer_thread: threading.Thread | None = None
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None

        self._eval_batch_kwargs: set[str] | None = None
        self._eval_batch_has_varkw = False

        self._stats_lock = threading.Lock()
        self._stats: dict[str, Any] = {
            "requests_total": 0,
            "requests_ok": 0,
            "requests_error": 0,
            "batches_total": 0,
            "batched_items_total": 0,
            "max_batch_seen": 0,
            "eval_ms_total": 0.0,
            "started_at": None,
        }

    def _inspect_calc(self) -> None:
        if hasattr(self._calc, "eval_batch") and callable(self._calc.eval_batch):
            try:
                sig = inspect.signature(self._calc.eval_batch)
                self._eval_batch_kwargs = set(sig.parameters.keys())
                self._eval_batch_has_varkw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                self._eval_batch_kwargs = None
                self._eval_batch_has_varkw = True

    def _bind_socket(self) -> None:
        if self._requested_endpoint is not None:
            kind, addr = extopt_client.parse_endpoint(self._requested_endpoint, allow_port_zero=True)
        elif self._requested_socket_path is not None:
            kind, addr = "unix", str(self._requested_socket_path)
        elif self._requested_port is not None:
            kind, addr = "tcp", (self._requested_host, self._requested_port)
        elif hasattr(socket, "AF_UNIX") and os.name == "posix":
            self._owned_temp_dir = _default_unix_socket_dir()
            kind, addr = "unix", str(self._owned_temp_dir / "extopt.sock")
        else:
            kind, addr = "tcp", (self._requested_host, 0)

        if kind == "unix":
            if not hasattr(socket, "AF_UNIX"):
                raise OSError("Unix domain sockets are unavailable on this platform; specify tcp:127.0.0.1:PORT.")
            sp = Path(addr)
            if len(str(sp).encode("utf-8")) >= 100:
                raise ValueError(f"Unix socket path too long ({len(str(sp))} bytes >= 100): {sp}")
            sp.parent.mkdir(parents=True, exist_ok=True)
            if sp.exists() or sp.is_symlink():
                try:
                    st = os.lstat(sp)
                except OSError:
                    st = None
                if st is not None and stat.S_ISSOCK(st.st_mode):
                    sp.unlink(missing_ok=True)
                else:
                    raise ValueError(f"Refusing to overwrite non-socket file at {sp}.")
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                srv.bind(str(sp))
                try:
                    os.chmod(sp, 0o600)
                except OSError:
                    pass
                srv.listen(128)
                srv.settimeout(0.2)
            except Exception:
                srv.close()
                raise
            self._sock = srv
            self._owned_unix_sock = sp
            self.endpoint = f"unix:{sp}"
            return

        host, port = addr
        if port < 0 or port > 65535:
            raise ValueError(f"Invalid TCP port {port}; expected 0..65535.")
        af = socket.AF_INET6 if ":" in host else socket.AF_INET
        srv = socket.socket(af, socket.SOCK_STREAM)
        try:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((host, port))
            srv.listen(128)
            srv.settimeout(0.2)
            bound_host, bound_port = srv.getsockname()[:2]
        except Exception:
            srv.close()
            raise
        self._sock = srv
        if ":" in bound_host:
            self.endpoint = f"tcp:[{bound_host}]:{bound_port}"
        else:
            self.endpoint = f"tcp:{bound_host}:{bound_port}"

    def start(self) -> "ExtOptServer":
        """Load the calculator (if not injected), bind the socket, and launch worker threads."""
        with self._lock:
            if self._started:
                return self
            self._stop_event.clear()
            if self._calc is None:
                self._calc = _build_calculator(
                    model=self._model,
                    lot=self._lot,
                    device=self._device,
                    dtype=self._dtype,
                    precision=self._precision,
                )
            self._inspect_calc()
            self._bind_socket()
            with self._stats_lock:
                self._stats["started_at"] = time.time()
            self._pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(32, self.max_batch * 2),
                thread_name_prefix="mena-extopt-conn",
            )
            self._infer_thread = threading.Thread(target=self._infer_loop, name="mena-extopt-infer", daemon=True)
            self._accept_thread = threading.Thread(target=self._accept_loop, name="mena-extopt-accept", daemon=True)
            self._infer_thread.start()
            self._accept_thread.start()
            self._started = True
        return self

    def request_stop(self) -> None:
        """Signal the server to stop asynchronously (safe to call from signal or RPC handler)."""
        self._stop_event.set()
        self._queue.put(None)

    def wait_until_stopped(self, poll_interval: float = 0.2) -> None:
        """Block until `request_stop()` or `stop()` is called."""
        while not self._stop_event.wait(timeout=poll_interval):
            pass

    def stop(self) -> None:
        """Stop accepting connections, drain inference cleanly, and clean up socket resources."""
        with self._lock:
            if not self._started and self._sock is None:
                return
            self._stop_event.set()
            sock = self._sock
            self._sock = None
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            self._queue.put(None)
            accept_t = self._accept_thread
            infer_t = self._infer_thread
            pool = self._pool
            self._accept_thread = None
            self._infer_thread = None
            self._pool = None
            self._started = False

        if accept_t is not None and accept_t is not threading.current_thread():
            accept_t.join(timeout=5.0)
        if infer_t is not None and infer_t is not threading.current_thread():
            infer_t.join(timeout=10.0)
        if pool is not None:
            pool.shutdown(wait=True)

        # Wake any items still queued after shutdown.
        while True:
            try:
                leftover = self._queue.get_nowait()
            except queue.Empty:
                break
            if leftover is not None and not leftover.done.is_set():
                leftover.error = "Server shutting down before evaluation."
                leftover.done.set()

        if self._owned_unix_sock is not None:
            try:
                self._owned_unix_sock.unlink(missing_ok=True)
            except OSError:
                pass
            self._owned_unix_sock = None
        if self._owned_temp_dir is not None:
            shutil.rmtree(self._owned_temp_dir, ignore_errors=True)
            self._owned_temp_dir = None

    def __enter__(self) -> "ExtOptServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def stats(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of server throughput and batching statistics."""
        with self._stats_lock:
            s = dict(self._stats)
        batches = int(s["batches_total"])
        s["mean_batch_size"] = (float(s["batched_items_total"]) / batches) if batches > 0 else 0.0
        s["endpoint"] = self.endpoint
        s["batch_window_ms"] = self.batch_window_ms
        s["max_batch"] = self.max_batch
        return s

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                conn, _ = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            pool = self._pool
            if pool is None or self._stop_event.is_set():
                try:
                    conn.close()
                except OSError:
                    pass
                break
            try:
                pool.submit(self._handle_connection, conn)
            except RuntimeError:
                try:
                    conn.close()
                except OSError:
                    pass
                break

    def _send_json(self, conn: socket.socket, payload: dict[str, Any]) -> None:
        wire = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        conn.sendall(wire)

    def _handle_connection(self, conn: socket.socket) -> None:
        with conn:
            try:
                conn.settimeout(30.0)
                try:
                    if conn.family in (socket.AF_INET, socket.AF_INET6):
                        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                raw = _read_request_line(conn)
                if not raw:
                    self._send_json(conn, {"ok": False, "error": "Empty request."})
                    return
                req = json.loads(raw.decode("utf-8"))
                if not isinstance(req, dict):
                    self._send_json(conn, {"ok": False, "error": "Request must be a JSON object."})
                    return
            except Exception as exc:  # noqa: BLE001
                try:
                    self._send_json(conn, {"ok": False, "error": f"Malformed request: {exc}"})
                except OSError:
                    pass
                return

            cmd = req.get("cmd")
            if cmd is not None:
                if cmd == "ping":
                    self._send_json(conn, {"ok": True, "pong": True, "endpoint": self.endpoint})
                elif cmd == "stats":
                    self._send_json(conn, {"ok": True, "stats": self.stats()})
                elif cmd == "shutdown":
                    self._send_json(conn, {"ok": True, "stopping": True})
                    self.request_stop()
                else:
                    self._send_json(conn, {"ok": False, "error": f"Unknown command {cmd!r}."})
                return

            extinp = req.get("extinp")
            if not isinstance(extinp, str) or not extinp.strip():
                self._send_json(conn, {"ok": False, "error": "Request must specify 'extinp' or 'cmd'."})
                return

            t0 = time.perf_counter()
            try:
                parsed = parse_extinp(extinp)
                atoms = read_xyz_to_atoms(
                    parsed["xyz_path"],
                    charge=parsed["charge"],
                    multiplicity=parsed["multiplicity"],
                )
            except Exception as exc:  # noqa: BLE001
                with self._stats_lock:
                    self._stats["requests_total"] += 1
                    self._stats["requests_error"] += 1
                self._send_json(conn, {"ok": False, "error": str(exc)})
                return

            item = _PendingItem(parsed, atoms)
            self._queue.put(item)
            item.done.wait()

            if item.error is not None or item.result is None:
                with self._stats_lock:
                    self._stats["requests_total"] += 1
                    self._stats["requests_error"] += 1
                self._send_json(conn, {"ok": False, "error": item.error or "Evaluation failed."})
                return

            try:
                res = item.result
                energy_eV = float(res["energy_eV"])
                forces_eV_A = res.get("forces_eV_A") if item.do_gradient else None
                engrad_path = write_engrad(
                    parsed["engrad_path"],
                    len(atoms),
                    energy_eV,
                    forces_eV_A=forces_eV_A,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self._stats_lock:
                    self._stats["requests_total"] += 1
                    self._stats["requests_ok"] += 1
                self._send_json(
                    conn,
                    {
                        "ok": True,
                        "engrad": str(engrad_path),
                        "energy_Ha": energy_eV / HARTREE_EV,
                        "do_gradient": item.do_gradient,
                        "batch_size": int(res.get("batch_size", 1)),
                        "elapsed_ms": round(elapsed_ms, 3),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                with self._stats_lock:
                    self._stats["requests_total"] += 1
                    self._stats["requests_error"] += 1
                try:
                    self._send_json(conn, {"ok": False, "error": str(exc)})
                except OSError:
                    pass

    def _eval_single(self, atoms: Any, properties: tuple[str, ...]) -> dict[str, Any]:
        from ase.calculators.calculator import all_changes

        self._calc.calculate(atoms, properties=list(properties), system_changes=all_changes)
        res = dict(self._calc.results)
        out: dict[str, Any] = {"energy_eV": float(res["energy"]), "batch_size": 1}
        if "forces" in properties:
            if "forces" not in res or res["forces"] is None:
                raise RuntimeError("Calculator did not return forces for do_gradient=1 request.")
            out["forces_eV_A"] = res["forces"]
        return out

    def _call_eval_batch(self, atoms_list: list[Any], properties: tuple[str, ...]) -> list[dict[str, Any]]:
        kw: dict[str, Any] = {}
        if self._eval_batch_has_varkw or (self._eval_batch_kwargs and "properties" in self._eval_batch_kwargs):
            kw["properties"] = properties
        if self._eval_batch_has_varkw or (self._eval_batch_kwargs and "max_atoms" in self._eval_batch_kwargs):
            kw["max_atoms"] = self.max_atoms
        if self._eval_batch_has_varkw or (self._eval_batch_kwargs and "max_batch" in self._eval_batch_kwargs):
            kw["max_batch"] = self.max_batch
        return list(self._calc.eval_batch(atoms_list, **kw))

    def _eval_group(self, group: list[_PendingItem], need_grad: bool) -> None:
        if not group:
            return
        props: tuple[str, ...] = ("energy", "forces") if need_grad else ("energy",)
        can_batch = len(group) > 1 and hasattr(self._calc, "eval_batch") and callable(self._calc.eval_batch)

        if can_batch:
            t0 = time.perf_counter()
            try:
                raw_results = self._call_eval_batch([it.atoms for it in group], props)
                if len(raw_results) != len(group):
                    raise RuntimeError(f"eval_batch returned {len(raw_results)} results for {len(group)} structures.")
                eval_ms = (time.perf_counter() - t0) * 1000.0
                bsz = len(group)
                for it, raw in zip(group, raw_results):
                    out: dict[str, Any] = {"energy_eV": float(raw["energy"]), "batch_size": bsz}
                    if need_grad:
                        if "forces" not in raw or raw["forces"] is None:
                            raise RuntimeError("eval_batch did not return forces for do_gradient=1 request.")
                        out["forces_eV_A"] = raw["forces"]
                    it.result = out
                    it.done.set()
                with self._stats_lock:
                    self._stats["batches_total"] += 1
                    self._stats["batched_items_total"] += bsz
                    if bsz > self._stats["max_batch_seen"]:
                        self._stats["max_batch_seen"] = bsz
                    self._stats["eval_ms_total"] += eval_ms
                return
            except Exception:  # noqa: BLE001
                # Isolate failures by falling back to single-structure evaluation so one bad frame
                # never breaks healthy concurrent walkers.
                pass

        for it in group:
            t0 = time.perf_counter()
            try:
                it.result = self._eval_single(it.atoms, props)
                eval_ms = (time.perf_counter() - t0) * 1000.0
                with self._stats_lock:
                    self._stats["batches_total"] += 1
                    self._stats["batched_items_total"] += 1
                    if 1 > self._stats["max_batch_seen"]:
                        self._stats["max_batch_seen"] = 1
                    self._stats["eval_ms_total"] += eval_ms
            except Exception as exc:  # noqa: BLE001
                it.error = str(exc)
            finally:
                it.done.set()

    def _infer_loop(self) -> None:
        while True:
            try:
                first = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue
            if first is None:
                break

            batch: list[_PendingItem] = [first]
            stop_after = False

            # Dynamic micro-batching window: coalesce concurrent PALn requests into one GPU forward pass.
            if self.max_batch > 1:
                deadline = time.perf_counter() + (self.batch_window_ms / 1000.0)
                while len(batch) < self.max_batch:
                    rem = deadline - time.perf_counter()
                    try:
                        nxt = self._queue.get(timeout=rem) if rem > 0.0 else self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        stop_after = True
                        break
                    batch.append(nxt)

            grad_items = [it for it in batch if it.do_gradient]
            energy_items = [it for it in batch if not it.do_gradient]
            if grad_items:
                self._eval_group(grad_items, need_grad=True)
            if energy_items:
                self._eval_group(energy_items, need_grad=False)

            if stop_after:
                break


# ---------------------------------------------------------------------------
# CLI subcommand wiring (`add_extopt_subparser` / `run_extopt_cli`)
# ---------------------------------------------------------------------------

def add_extopt_subparser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the `mena extopt` subcommand (`setup`, `serve`, `run`, `client`)."""
    ep = subparsers.add_parser(
        "extopt",
        help="external energy/gradient bridge for ORCA !ExtOpt (zero extra deps)",
        description=(
            "External energy/gradient bridge for ORCA !ExtOpt / !GOAT ExtOpt.\n\n"
            f"{NON_AFFILIATION_NOTICE}\n{SCOPE_NOTICE}"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    esub = ep.add_subparsers(dest="extopt_cmd", metavar="subcommand")

    # `mena extopt setup`
    ps = esub.add_parser("setup", help="build/locate fast client and print copy-paste ORCA !ExtOpt config")
    ps.add_argument("--model", default="auto", help="Mena model id (default: auto, picks molecular default)")
    ps.add_argument("--lot", default="auto", help="Level of theory (default: auto)")
    ps.add_argument("--device", default="auto", help="Compute device: auto, mps, cuda, cpu (default: auto)")
    ps.add_argument("--endpoint", default=None, help="Bind a fixed endpoint into a wrapper script (e.g. unix:/tmp/mena.sock)")
    ps.add_argument("--no-compile", action="store_true", help="Skip C compilation and generate the pure-Python stdlib shim")
    ps.add_argument("--out-dir", default=None, help="Directory for client binary/shim (default: ~/.mena/bin)")

    # `mena extopt serve`
    pv = esub.add_parser("serve", help="run persistent warm Mena server with dynamic micro-batching")
    pv.add_argument("--model", default="auto", help="Mena model id (default: auto)")
    pv.add_argument("--lot", default="auto", help="Level of theory (default: auto)")
    pv.add_argument("--device", default="auto", help="Compute device: auto, mps, cuda, cpu (default: auto)")
    pv.add_argument("--dtype", default="float32", choices=["float32", "float64"], help="Floating-point dtype (default: float32)")
    pv.add_argument("--precision", default="auto", choices=["auto", "fp32_ieee", "exact"], help="Precision mode (default: auto)")
    pv.add_argument("--endpoint", default=None, help="Explicit endpoint ('unix:/path.sock' or 'tcp:127.0.0.1:PORT')")
    pv.add_argument("--socket", default=None, help="Unix socket path shortcut (equivalent to --endpoint unix:PATH)")
    pv.add_argument("--port", type=int, default=None, help="Localhost TCP port shortcut (0 picks a free port)")
    pv.add_argument("--batch-window-ms", type=float, default=2.0, help="Dynamic micro-batch coalescing window in ms (default: 2.0)")
    pv.add_argument("--max-batch", type=int, default=64, help="Maximum structures per GPU micro-batch (default: 64)")

    # `mena extopt run`
    pr = esub.add_parser("run", help="start a temporary warm server and run ORCA against it automatically")
    pr.add_argument("input_file", help="ORCA input file (e.g. job.inp)")
    pr.add_argument("--orca-cmd", default="orca", help="ORCA executable name or path (default: orca)")
    pr.add_argument("--model", default="auto", help="Mena model id (default: auto)")
    pr.add_argument("--lot", default="auto", help="Level of theory (default: auto)")
    pr.add_argument("--device", default="auto", help="Compute device: auto, mps, cuda, cpu (default: auto)")
    pr.add_argument("--dtype", default="float32", choices=["float32", "float64"], help="Floating-point dtype (default: float32)")
    pr.add_argument("--precision", default="auto", choices=["auto", "fp32_ieee", "exact"], help="Precision mode (default: auto)")
    pr.add_argument("--batch-window-ms", type=float, default=2.0, help="Dynamic micro-batch coalescing window in ms (default: 2.0)")
    pr.add_argument("--max-batch", type=int, default=64, help="Maximum structures per GPU micro-batch (default: 64)")
    pr.add_argument("--no-compile", action="store_true", help="Use pure-Python stdlib shim instead of compiled C client")
    pr.add_argument("--extra-args", action="append", default=None, help="Extra arguments forwarded to ORCA (shell-split; repeatable)")

    # `mena extopt client`
    pc = esub.add_parser("client", help="invoke the extopt client directly on an .extinp.tmp file")
    pc.add_argument("extinp", nargs="?", help="Path to ORCA .extinp.tmp file")
    pc.add_argument("--endpoint", default=None, help=f"Server endpoint (default: ${extopt_client.ENDPOINT_ENV})")
    pc.add_argument("--timeout", type=float, default=300.0, help="Socket timeout in seconds (default: 300)")
    cgrp = pc.add_mutually_exclusive_group()
    cgrp.add_argument("--ping", action="store_true", help="Ping the server")
    cgrp.add_argument("--stats", action="store_true", help="Query server statistics")
    cgrp.add_argument("--shutdown", action="store_true", help="Request clean server shutdown")

    ep.set_defaults(_extopt_parser=ep)
    return ep


def _format_serve_cmd(model: str, lot: str, device: str, endpoint: str) -> str:
    parts = ["mena", "extopt", "serve"]
    if model != "auto":
        parts.extend(["--model", model])
    if lot != "auto":
        parts.extend(["--lot", lot])
    if device != "auto":
        parts.extend(["--device", device])
    parts.extend(["--endpoint", endpoint])
    return " ".join(shlex.quote(p) for p in parts)


def _cmd_setup(ns: argparse.Namespace) -> int:
    info = extopt_c.build_or_get_client(
        target_dir=ns.out_dir,
        compile_c=not bool(ns.no_compile),
        endpoint=ns.endpoint,
    )
    suggested_ep = ns.endpoint or (
        "unix:/tmp/mena-extopt.sock" if os.name == "posix" else "tcp:127.0.0.1:47321"
    )
    serve_cmd = _format_serve_cmd(ns.model, ns.lot, ns.device, suggested_ep)

    print(f"Client ready ({info['kind']}): {info['path']}")
    print(f"  {info['note']}")
    print()
    print("Option 1 — One-command run (starts/stops warm server automatically):")
    print("  Put `! GOAT ExtOpt` (or `! Opt ExtOpt`) in your ORCA input (no ProgExt path needed), then run:")
    print(f"    mena extopt run job.inp" + (f" --model {ns.model}" if ns.model != "auto" else ""))
    print()
    print("Option 2 — Persistent warm server + ORCA %method ProgExt:")
    print("  1. Start the warm server in one terminal:")
    print(f"     {serve_cmd}")
    if not ns.endpoint:
        print("  2. Export the endpoint in the shell where you run ORCA:")
        print(f"     export {extopt_client.ENDPOINT_ENV}={shlex.quote(suggested_ep)}")
    print("  3. Copy-paste into your ORCA input file:")
    print()
    print("     ! GOAT ExtOpt")
    print("     %pal nprocs 8 end")
    print("     %method")
    print(f'       ProgExt "{info["path"]}"')
    print("     end")
    print("     * xyzfile 0 1 molecule.xyz")
    print()
    print(f"Notice: {NON_AFFILIATION_NOTICE}")
    print(f"{SCOPE_NOTICE}")
    return 0


def _cmd_serve(ns: argparse.Namespace) -> int:
    srv = ExtOptServer(
        model=ns.model,
        lot=ns.lot,
        device=ns.device,
        dtype=ns.dtype,
        precision=ns.precision,
        endpoint=ns.endpoint,
        socket_path=ns.socket,
        port=ns.port,
        batch_window_ms=ns.batch_window_ms,
        max_batch=ns.max_batch,
    )

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None

    def _on_signal(_signum, _frame) -> None:
        srv.request_stop()

    is_main = threading.current_thread() is threading.main_thread()
    if is_main:
        signal.signal(signal.SIGINT, _on_signal)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _on_signal)

    try:
        srv.start()
        print(f"{extopt_client.ENDPOINT_ENV}={srv.endpoint}", flush=True)
        print(
            f"mena extopt server ready on {srv.endpoint} "
            f"(model={ns.model}, lot={ns.lot}, device={ns.device}, "
            f"batch_window_ms={ns.batch_window_ms}, max_batch={ns.max_batch})",
            flush=True,
        )
        srv.wait_until_stopped()
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()
        if is_main:
            signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_sigterm)

    st = srv.stats()
    print(
        f"mena extopt server stopped "
        f"(requests={st['requests_ok']}/{st['requests_total']}, "
        f"batches={st['batches_total']}, max_batch={st['max_batch_seen']}, "
        f"mean_batch={st['mean_batch_size']:.2f})",
        file=sys.stderr,
        flush=True,
    )
    return 0


def _resolve_executable(cmd: str) -> str | None:
    p = Path(cmd).expanduser()
    if p.is_file() and os.access(p, os.X_OK):
        return str(p.resolve())
    return shutil.which(cmd)


def run_orca_with_server(
    input_file: str | Path,
    *,
    orca_cmd: str = "orca",
    model: str = "auto",
    lot: str = "auto",
    device: str = "auto",
    dtype: str = "float32",
    precision: str = "auto",
    batch_window_ms: float = 2.0,
    max_batch: int = 64,
    compile_c: bool = True,
    extra_args: list[str] | None = None,
    calc: Any = None,
) -> int:
    """Start a private `ExtOptServer`, run `<orca_cmd> <input_file>`, and tear down cleanly."""
    inp = Path(input_file).expanduser()
    if not inp.is_file():
        print(f"mena extopt run: input file not found: {inp}", file=sys.stderr)
        return 2

    orca_bin = _resolve_executable(orca_cmd)
    if orca_bin is None:
        print(
            f"mena extopt run: executable {orca_cmd!r} not found on PATH.\n"
            f"Pass --orca-cmd /path/to/orca. {NON_AFFILIATION_NOTICE}",
            file=sys.stderr,
        )
        return 127

    client_info = extopt_c.build_or_get_client(compile_c=compile_c)
    extra = [tok for item in (extra_args or []) for tok in shlex.split(item)]

    with ExtOptServer(
        calc=calc,
        model=model,
        lot=lot,
        device=device,
        dtype=dtype,
        precision=precision,
        batch_window_ms=batch_window_ms,
        max_batch=max_batch,
    ) as srv:
        with tempfile.TemporaryDirectory(prefix="mena-extopt-run-") as td:
            wrapper = extopt_c.write_endpoint_wrapper(
                client_info["client_path"],
                srv.endpoint,
                td,
                name="mena-extopt-wrapper.cmd" if os.name == "nt" else "mena-extopt-wrapper",
            )
            env = dict(os.environ)
            env["EXTOPTEXE"] = str(wrapper)
            env[extopt_client.ENDPOINT_ENV] = srv.endpoint
            env["MENA_EXTOPT_CLIENT"] = str(client_info["client_path"])

            proc = subprocess.run([orca_bin, str(inp), *extra], env=env, check=False)
            return int(proc.returncode)


def _cmd_run(ns: argparse.Namespace) -> int:
    return run_orca_with_server(
        ns.input_file,
        orca_cmd=ns.orca_cmd,
        model=ns.model,
        lot=ns.lot,
        device=ns.device,
        dtype=ns.dtype,
        precision=ns.precision,
        batch_window_ms=ns.batch_window_ms,
        max_batch=ns.max_batch,
        compile_c=not bool(ns.no_compile),
        extra_args=ns.extra_args,
    )


def _cmd_client(ns: argparse.Namespace) -> int:
    argv: list[str] = []
    if ns.endpoint:
        argv.extend(["--endpoint", ns.endpoint])
    if ns.timeout is not None:
        argv.extend(["--timeout", str(ns.timeout)])
    if ns.ping:
        argv.append("--ping")
    elif ns.stats:
        argv.append("--stats")
    elif ns.shutdown:
        argv.append("--shutdown")
    if ns.extinp:
        argv.append(ns.extinp)
    return extopt_client.main(argv)


def run_extopt_cli(ns: argparse.Namespace) -> int:
    """Execute a parsed `mena extopt ...` namespace and return a POSIX exit code."""
    sub = getattr(ns, "extopt_cmd", None)
    if sub == "setup":
        return _cmd_setup(ns)
    if sub == "serve":
        return _cmd_serve(ns)
    if sub == "run":
        return _cmd_run(ns)
    if sub == "client":
        return _cmd_client(ns)
    parser = getattr(ns, "_extopt_parser", None)
    if parser is not None:
        parser.print_help()
    else:
        print("usage: mena extopt {setup,serve,run,client} ...")
        print(NON_AFFILIATION_NOTICE)
    return 0

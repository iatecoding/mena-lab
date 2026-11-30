"""Clean-room C99 client builder and pure-Python fallback shim for `mena extopt`.

Compiles a tiny POSIX C99 socket client (`AF_UNIX` + `AF_INET`/`AF_INET6` TCP)
into `~/.mena/bin/` (cached by SHA-256 hash of the C source) so each ORCA `!ExtOpt`
evaluation incurs sub-millisecond client startup overhead instead of spawning a
fresh Python interpreter per gradient call. When no C compiler is available,
`compile_c=False`, or on Windows, falls back cleanly to an executable pure-Python
stdlib shim invoking `mena_app/extopt_client.py` directly with `-S`.

Zero non-stdlib dependencies at import time.

Copyright 2026 Mena-Lab contributors. Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from mena_app import paths
from mena_app.extopt_client import ENDPOINT_ENV

# Clean-room Apache-2.0 C99 POSIX client for the Mena extopt JSON-over-socket protocol.
C_CLIENT_SOURCE = r"""/* Clean-room Apache-2.0 C99 client for `mena extopt serve`. */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <limits.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static int write_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static ssize_t read_line(int fd, char *buf, size_t cap) {
    size_t used = 0;
    while (used + 1 < cap) {
        ssize_t n = read(fd, buf + used, cap - 1 - used);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;
        used += (size_t)n;
        if (memchr(buf + used - (size_t)n, '\n', (size_t)n) != NULL) break;
    }
    buf[used] = '\0';
    return (ssize_t)used;
}

static int json_escape(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p != '\0'; ++p) {
        unsigned char c = *p;
        if (c == '"' || c == '\\') {
            if (j + 2 >= cap) return -1;
            dst[j++] = '\\';
            dst[j++] = (char)c;
        } else if (c < 0x20) {
            int n = snprintf(dst + j, cap - j, "\\u%04x", (unsigned int)c);
            if (n < 0 || j + (size_t)n >= cap) return -1;
            j += (size_t)n;
        } else {
            if (j + 1 >= cap) return -1;
            dst[j++] = (char)c;
        }
    }
    dst[j] = '\0';
    return 0;
}

static int connect_unix(const char *path) {
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    if (strlen(path) >= sizeof(addr.sun_path)) {
        fprintf(stderr, "mena-extopt-client: Unix socket path too long: %s\n", path);
        return -1;
    }
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        perror("mena-extopt-client: socket(AF_UNIX)");
        return -1;
    }
    addr.sun_family = AF_UNIX;
    strcpy(addr.sun_path, path);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        fprintf(stderr, "mena-extopt-client: connect(%s): %s\n", path, strerror(errno));
        close(fd);
        return -1;
    }
    return fd;
}

static int connect_tcp(const char *spec) {
    const char *colon = strrchr(spec, ':');
    if (!colon || colon == spec || *(colon + 1) == '\0') {
        fprintf(stderr, "mena-extopt-client: invalid TCP endpoint 'tcp:%s'\n", spec);
        return -1;
    }
    char host[512];
    size_t hlen = (size_t)(colon - spec);
    const char *hstart = spec;
    if (hlen >= 2 && spec[0] == '[' && spec[hlen - 1] == ']') {
        hstart = spec + 1;
        hlen -= 2;
    }
    if (hlen == 0 || hlen >= sizeof(host)) {
        fprintf(stderr, "mena-extopt-client: invalid TCP host in 'tcp:%s'\n", spec);
        return -1;
    }
    memcpy(host, hstart, hlen);
    host[hlen] = '\0';
    const char *port = colon + 1;

    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    int gai = getaddrinfo(host, port, &hints, &res);
    if (gai != 0) {
        fprintf(stderr, "mena-extopt-client: resolve %s:%s: %s\n", host, port, gai_strerror(gai));
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *rp = res; rp != NULL; rp = rp->ai_next) {
        fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) {
        fprintf(stderr, "mena-extopt-client: failed to connect to tcp:%s\n", spec);
    }
    return fd;
}

static int response_is_ok(const char *resp) {
    const char *p = resp;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p != '{') return 0;
    ++p;
    while (*p == ' ' || *p == '\t') ++p;
    if (strncmp(p, "\"ok\"", 4) != 0) return 0;
    p += 4;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != ':') return 0;
    ++p;
    while (*p == ' ' || *p == '\t') ++p;
    return strncmp(p, "true", 4) == 0 && (p[4] == ',' || p[4] == '}' || p[4] == ' ' || p[4] == '\t');
}

int main(int argc, char **argv) {
    const char *endpoint = NULL;
    const char *extinp = NULL;
    const char *cmd = NULL;
    int end_opts = 0;

    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (!end_opts && strcmp(a, "--") == 0) {
            end_opts = 1;
        } else if (!end_opts && strcmp(a, "--endpoint") == 0 && i + 1 < argc) {
            endpoint = argv[++i];
        } else if (!end_opts && strncmp(a, "--endpoint=", 11) == 0) {
            endpoint = a + 11;
        } else if (!end_opts && strcmp(a, "--ping") == 0) {
            cmd = "ping";
        } else if (!end_opts && strcmp(a, "--stats") == 0) {
            cmd = "stats";
        } else if (!end_opts && strcmp(a, "--shutdown") == 0) {
            cmd = "shutdown";
        } else if (!end_opts && a[0] == '-') {
            fprintf(stderr, "mena-extopt-client: unknown option '%s'\n", a);
            return 2;
        } else if (!extinp) {
            extinp = a;
        }
    }

    if (!endpoint || endpoint[0] == '\0') {
        endpoint = getenv("MENA_EXTOPT_ENDPOINT");
    }
    if (!endpoint || endpoint[0] == '\0') {
        fprintf(stderr, "mena-extopt-client: no endpoint (pass --endpoint or set MENA_EXTOPT_ENDPOINT)\n");
        return 2;
    }

    char payload[PATH_MAX * 2 + 128];
    if (cmd) {
        snprintf(payload, sizeof(payload), "{\"cmd\":\"%s\"}\n", cmd);
    } else {
        if (!extinp) {
            fprintf(stderr, "mena-extopt-client: missing <extinp.tmp> path\n");
            return 2;
        }
        char abs_path[PATH_MAX];
        if (realpath(extinp, abs_path) == NULL) {
            if (extinp[0] == '/') {
                snprintf(abs_path, sizeof(abs_path), "%s", extinp);
            } else {
                char cwd[PATH_MAX];
                if (getcwd(cwd, sizeof(cwd)) == NULL) {
                    snprintf(abs_path, sizeof(abs_path), "%s", extinp);
                } else {
                    snprintf(abs_path, sizeof(abs_path), "%s/%s", cwd, extinp);
                }
            }
        }
        char escaped[PATH_MAX * 2];
        if (json_escape(abs_path, escaped, sizeof(escaped)) != 0) {
            fprintf(stderr, "mena-extopt-client: extinp path too long\n");
            return 2;
        }
        snprintf(payload, sizeof(payload), "{\"extinp\":\"%s\"}\n", escaped);
    }

    int fd = -1;
    if (strncmp(endpoint, "unix:", 5) == 0) {
        fd = connect_unix(endpoint + 5);
    } else if (endpoint[0] == '/') {
        fd = connect_unix(endpoint);
    } else if (strncmp(endpoint, "tcp:", 4) == 0) {
        fd = connect_tcp(endpoint + 4);
    } else {
        fprintf(stderr, "mena-extopt-client: unsupported endpoint '%s'\n", endpoint);
        return 2;
    }
    if (fd < 0) return 1;

    if (write_all(fd, payload, strlen(payload)) != 0) {
        perror("mena-extopt-client: write");
        close(fd);
        return 1;
    }

    char resp[16384];
    ssize_t nread = read_line(fd, resp, sizeof(resp));
    close(fd);
    if (nread <= 0) {
        fprintf(stderr, "mena-extopt-client: empty response from server (%s)\n", endpoint);
        return 1;
    }

    if (cmd) {
        fputs(resp, stdout);
        if (resp[nread - 1] != '\n') fputc('\n', stdout);
    }
    if (response_is_ok(resp)) return 0;

    fprintf(stderr, "mena-extopt-client: server error: %s", resp);
    if (resp[nread - 1] != '\n') fputc('\n', stderr);
    return 1;
}
"""


def _source_sha256() -> str:
    return hashlib.sha256(C_CLIENT_SOURCE.encode("utf-8")).hexdigest()


def _find_c_compiler() -> str | None:
    if os.name != "posix":
        return None
    for cand in ("cc", "clang", "gcc"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _make_executable(path: Path) -> None:
    if os.name == "posix":
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _atomic_write_text(path: Path, text: str, *, executable: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
        if executable:
            _make_executable(tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def _compile_c_binary(bin_dir: Path, compiler: str) -> tuple[Path, bool]:
    """Compile (or reuse SHA-256 cached) C99 client binary in `bin_dir`."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    dest = bin_dir / "mena-extopt-client"
    hash_file = bin_dir / "mena-extopt-client.sha256"
    want_hash = _source_sha256()

    if dest.is_file() and os.access(dest, os.X_OK) and hash_file.is_file():
        try:
            if hash_file.read_text(encoding="utf-8").strip() == want_hash:
                return dest, False
        except OSError:
            pass

    with tempfile.TemporaryDirectory(prefix=".mena-extopt-cc-", dir=str(bin_dir)) as td:
        td_path = Path(td)
        src_path = td_path / "extopt_client.c"
        out_path = td_path / "mena-extopt-client"
        src_path.write_text(C_CLIENT_SOURCE, encoding="utf-8")
        proc = subprocess.run(
            [compiler, "-O2", "-std=c99", "-Wall", "-Wextra", "-o", str(out_path), str(src_path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not out_path.is_file():
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            raise RuntimeError(f"C compiler {compiler!r} failed: {err}")
        _make_executable(out_path)
        os.replace(out_path, dest)
    _atomic_write_text(hash_file, want_hash + "\n", executable=False)
    return dest, True


def _write_python_shim(bin_dir: Path) -> Path:
    """Create an executable pure-Python stdlib shim invoking `extopt_client.py` with `-S`."""
    client_py = Path(__file__).resolve().parent / "extopt_client.py"
    py_exe = sys.executable or "python3"
    if os.name == "nt":
        dest = bin_dir / "mena-extopt-client.cmd"
        body = f'@echo off\r\n"{py_exe}" -S "{client_py}" %*\r\n'
        return _atomic_write_text(dest, body, executable=False)
    dest = bin_dir / "mena-extopt-client-py"
    body = f"#!/bin/sh\nexec {shlex.quote(py_exe)} -S {shlex.quote(str(client_py))} \"$@\"\n"
    return _atomic_write_text(dest, body, executable=True)


def write_endpoint_wrapper(
    client_path: Path | str,
    endpoint: str,
    target_dir: Path | str,
    *,
    name: str | None = None,
) -> Path:
    """Write an executable wrapper script that binds `MENA_EXTOPT_ENDPOINT` to `endpoint`."""
    tdir = Path(target_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{client_path}\0{endpoint}".encode("utf-8")).hexdigest()[:10]
    if os.name == "nt":
        fname = name or f"mena-extopt-ep-{digest}.cmd"
        dest = tdir / fname
        body = (
            "@echo off\r\n"
            f'set "{ENDPOINT_ENV}={endpoint}"\r\n'
            f'"{client_path}" %*\r\n'
        )
        return _atomic_write_text(dest, body, executable=False)
    fname = name or f"mena-extopt-ep-{digest}"
    dest = tdir / fname
    body = (
        "#!/bin/sh\n"
        f"{ENDPOINT_ENV}={shlex.quote(endpoint)}\n"
        f"export {ENDPOINT_ENV}\n"
        f"exec {shlex.quote(str(client_path))} \"$@\"\n"
    )
    return _atomic_write_text(dest, body, executable=True)


def build_or_get_client(
    target_dir: Path | str | None = None,
    *,
    compile_c: bool = True,
    endpoint: str | None = None,
) -> dict[str, Any]:
    """Build or locate the fast `mena extopt` client binary (C99) or Python stdlib shim.

    If `endpoint` is provided, also writes a tiny executable wrapper script that sets
    `MENA_EXTOPT_ENDPOINT` automatically and returns its path in `"path"` (with the
    underlying client binary/shim in `"client_path"`).
    """
    bin_dir = Path(target_dir).expanduser().resolve() if target_dir is not None else (paths.data_dir() / "bin")
    bin_dir.mkdir(parents=True, exist_ok=True)

    compiler = _find_c_compiler() if compile_c else None
    client_path: Path | None = None
    kind = "python"
    compiled = False
    note = ""

    if compile_c and compiler is not None:
        try:
            client_path, compiled = _compile_c_binary(bin_dir, compiler)
            kind = "c"
            note = (
                f"Compiled clean-room C99 client with {Path(compiler).name} (sub-millisecond startup)."
                if compiled
                else f"Reused cached C99 client binary ({Path(compiler).name})."
            )
        except Exception as exc:  # noqa: BLE001
            compiler = None
            note = f"C compilation unavailable ({exc}); using pure-Python stdlib shim."
    elif not compile_c:
        note = "Using pure-Python stdlib shim (--no-compile)."
    elif os.name != "posix":
        note = "Using pure-Python stdlib shim on non-POSIX platform."
    else:
        note = "No C compiler (cc/clang/gcc) found; using pure-Python stdlib shim."

    if client_path is None:
        client_path = _write_python_shim(bin_dir)
        kind = "python"
        compiled = False

    out_path = client_path
    if endpoint:
        out_path = write_endpoint_wrapper(client_path, endpoint, bin_dir)

    return {
        "path": str(out_path),
        "client_path": str(client_path),
        "kind": kind,
        "compiled": compiled,
        "compiler": compiler,
        "note": note,
    }

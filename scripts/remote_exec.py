"""Minimal SSH runner for the autodl box (used by the agent, not part of the paper pipeline).

Usage:
    python scripts/remote_exec.py "bash -lc 'hostname; nvidia-smi -L'"
    python scripts/remote_exec.py --timeout 3600 "bash -lc 'cd /root/autodl-tmp/dshg && python train.py'"

Credentials come from environment variables AUTODL_HOST / AUTODL_PORT / AUTODL_USER / AUTODL_PASS
so they never live in the repository.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import paramiko

HOST = os.environ.get("AUTODL_HOST", "connect.westc.seetacloud.com")
PORT = int(os.environ.get("AUTODL_PORT", "56953"))
USER = os.environ.get("AUTODL_USER", "root")

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def _password() -> str:
    pw = os.environ.get("AUTODL_PASS", "")
    if pw:
        return pw
    local = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".tmp", "autodl_pass.txt")
    if os.path.exists(local):
        with open(local, encoding="utf-8") as fh:
            return fh.read().strip()
    return ""


PASS = _password()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--b64", action="store_true", help="command is base64-encoded bash script (avoids quoting hell)")
    args = ap.parse_args()

    command = args.command
    if args.b64:
        import base64

        command = "bash -c " + "'" + ("echo %s | base64 -d | bash" % command) + "'"

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        HOST,
        port=PORT,
        username=USER,
        password=PASS,
        timeout=30,
        banner_timeout=60,
        auth_timeout=60,
        look_for_keys=False,
        allow_agent=False,
    )
    transport = client.get_transport()
    transport.set_keepalive(30)

    chan = transport.open_session()
    chan.settimeout(1.0)
    chan.exec_command(command)

    start = time.time()
    last = start
    buf_out: list[str] = []
    buf_err: list[str] = []

    def drain(stream, sink: list[str]) -> None:
        while True:
            data = stream.read(65536)
            if not data:
                break
            text = data.decode("utf-8", errors="replace")
            sink.append(text)
            if not args.quiet:
                sys.stdout.write(text)
                sys.stdout.flush()

    def pump() -> None:
        nonlocal last
        while not (chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready()):
            if chan.recv_ready():
                buf_out.append(chan.recv(65536).decode("utf-8", errors="replace"))
                if not args.quiet:
                    sys.stdout.write(buf_out[-1])
                    sys.stdout.flush()
                last = time.time()
            if chan.recv_stderr_ready():
                buf_err.append(chan.recv_stderr(65536).decode("utf-8", errors="replace"))
                if not args.quiet:
                    sys.stderr.write(buf_err[-1])
                    sys.stderr.flush()
                last = time.time()
            if time.time() - start > args.timeout:
                chan.close()
                raise TimeoutError(f"remote command exceeded {args.timeout:.0f}s")
            time.sleep(0.05)

    try:
        pump()
    except TimeoutError as exc:
        print(f"\n[remote_exec] {exc}", file=sys.stderr)
        client.close()
        return 124

    code = chan.recv_exit_status()
    client.close()
    if not args.quiet:
        sys.stdout.flush()
        print(f"\n[remote_exec] exit={code} wall={time.time() - start:.1f}s")
    return code


if __name__ == "__main__":
    sys.exit(main())

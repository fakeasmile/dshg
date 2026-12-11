"""SFTP upload helper for the autodl box (agent tooling, not paper code).

Usage:
    python scripts/remote_put.py local1 remote1 [local2 remote2 ...]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import paramiko

HOST = os.environ.get("AUTODL_HOST", "connect.westc.seetacloud.com")
PORT = int(os.environ.get("AUTODL_PORT", "56953"))
USER = os.environ.get("AUTODL_USER", "root")


def _password() -> str:
    pw = os.environ.get("AUTODL_PASS", "")
    if pw:
        return pw
    local = Path(__file__).resolve().parent.parent / ".tmp" / "autodl_pass.txt"
    if local.exists():
        return local.read_text(encoding="utf-8").strip()
    return ""


PASS = _password()


def main() -> int:
    args = sys.argv[1:]
    if len(args) % 2:
        print("need local/remote pairs", file=sys.stderr)
        return 2
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=30,
                   banner_timeout=60, auth_timeout=60, look_for_keys=False, allow_agent=False)
    sftp = client.open_sftp()

    def mkdirs(remote: str) -> None:
        parts = [p for p in remote.split("/") if p]
        cur = ""
        for p in parts:
            cur += "/" + p
            try:
                sftp.stat(cur)
            except IOError:
                sftp.mkdir(cur)

    for i in range(0, len(args), 2):
        local, remote = args[i], args[i + 1]
        if Path(local).is_dir():
            for root, _, files in os.walk(local):
                for f in files:
                    src = Path(root) / f
                    rel = src.relative_to(local).as_posix()
                    dst = f"{remote.rstrip('/')}/{rel}"
                    mkdirs(dst.rsplit("/", 1)[0])
                    sftp.put(str(src), dst)
                    print("put", dst)
        else:
            mkdirs(remote.rsplit("/", 1)[0])
            sftp.put(local, remote)
            print(f"put {local} -> {remote} ({Path(local).stat().st_size / 1e6:.1f} MB)")
    sftp.close()
    client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Issue object-storage credentials and check endpoint reachability."""
import argparse
import base64
import contextlib
import datetime
import hashlib
import hmac
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

pe = lambda value: urllib.parse.quote(str(value), safe="~")
string_to_sign = lambda params: "GET&%2F&" + pe("&".join(f"{pe(k)}={pe(v)}" for k, v in sorted(params.items())))

def policy(bucket, prefix):
    if not bucket or not (prefix := prefix.strip("/")) or any(c in bucket + prefix for c in "*?"):
        raise ValueError("bucket and prefix must be nonempty and contain no wildcards")
    return {"Version": "1", "Statement": [{"Effect": "Allow", "Action": ["oss:GetObject", "oss:PutObject", "oss:DeleteObject", "oss:AbortMultipartUpload", "oss:ListParts"], "Resource": [f"acs:oss:*:*:{bucket}/{prefix}/*"]}, {"Effect": "Allow", "Action": ["oss:ListObjects"], "Resource": [f"acs:oss:*:*:{bucket}"], "Condition": {"StringLike": {"oss:Prefix": [f"{prefix}/*"]}}}]}
def load_source(args):
    data = json.loads(Path(args.source).expanduser().read_text()) if args.source else ({"access_key_id": os.environ[args.ak_env], "access_key_secret": os.environ[args.sk_env]} if os.environ.get(args.ak_env) and os.environ.get(args.sk_env) else json.loads((Path.home() / ".config/ldm-rl/aliyun_oss.json").read_text()))
    if not all((res := {k: data[k] for k in ("access_key_id", "access_key_secret")}).values()):
        raise ValueError("source credentials must be nonempty")
    return res
def assume_role(args, source):
    p = {"Action": "AssumeRole", "Version": "2015-04-01", "Format": "JSON", "RoleArn": args.role_arn, "RoleSessionName": args.session_name, "DurationSeconds": str(args.duration), "AccessKeyId": source["access_key_id"], "SignatureMethod": "HMAC-SHA1", "SignatureVersion": "1.0", "SignatureNonce": str(uuid.uuid4()), "Timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **({} if args.no_policy else {"Policy": json.dumps(policy(args.bucket, args.prefix), separators=(",", ":"))})}
    p["Signature"] = base64.b64encode(hmac.new((source["access_key_secret"] + "&").encode(), string_to_sign(p).encode(), hashlib.sha1).digest()).decode()
    try:
        with urllib.request.urlopen(f"https://{args.sts_endpoint}/?" + "&".join(f"{pe(k)}={pe(v)}" for k, v in sorted(p.items())), timeout=10) as r:
            c = json.load(r)["Credentials"]
    except urllib.error.HTTPError as exc:
        msg = f"HTTP {exc.code}"
        with contextlib.suppress(ValueError, TypeError):
            msg = json.dumps({k: json.load(exc).get(k) for k in ("Code", "Message", "RequestId")}).replace(source["access_key_id"], "[redacted]").replace(source["access_key_secret"], "[redacted]")
        raise RuntimeError(f"AssumeRole failed: {msg}") from None
    return {"access_key_id": c["AccessKeyId"], "access_key_secret": c["AccessKeySecret"], "security_token": c["SecurityToken"], "expiration": c["Expiration"]}
def write_credentials(args, payload):
    target = Path(args.out).expanduser() if args.out else None
    fd, name = tempfile.mkstemp(dir=target.parent if target else None, prefix=".oss-credentials-")
    try:
        with os.fdopen(fd, "w") as s:
            json.dump(payload, s)
        if target:
            return os.replace(name, target)
        for cmd in ([args.cli_bin, "sandbox", "write", args.sandbox, "--path", args.sandbox_path + ".tmp", "--source", name, "--mode", "600"], [args.cli_bin, "sandbox", "run", args.sandbox, "--format", "json", "--timeout", "30", "--command", f"mv -f {shlex.quote(args.sandbox_path + '.tmp')} {shlex.quote(args.sandbox_path)}"]):
            res, ok = subprocess.run(cmd, capture_output=True, text=True, check=False), False
            with contextlib.suppress(ValueError, AttributeError):
                ok = bool((env := json.loads(res.stdout)).get("ok")) and (cmd[2] != "run" or (env.get("data") or {}).get("exit_code") == 0)
            if res.returncode or not ok:
                raise RuntimeError("sandbox credential transfer failed")
    finally:
        Path(name).unlink(missing_ok=True)
def issue(args):
    if bad := next((m for c, m in ((args.refresh_every is not None and not args.role_arn, "--refresh-every requires --role-arn"), (args.role_arn and args.duration < 900, "duration must be at least 900 seconds"), (args.role_arn and args.refresh_every is not None and (args.refresh_every <= 0 or args.duration - args.refresh_every < 900), "refresh interval must be positive and leave at least 900 seconds"), (args.role_arn and not args.no_policy and (not args.bucket or not args.prefix), "--bucket and --prefix are required for the scoped policy")) if c), None):
        raise ValueError(bad)
    source, failures = load_source(args), 0
    while True:
        try:
            write_credentials(args, p := assume_role(args, source) if args.role_arn else source)
            print(f"refreshed {args.out or args.sandbox_path}, mode={'sts' if args.role_arn else 'static'}, expires={p.get('expiration') or 'none'}", flush=True)
            if args.refresh_every is None:
                return 0
            failures, delay = 0, args.refresh_every
        except Exception:
            if args.refresh_every is None:
                raise
            print("credential refresh failed", file=sys.stderr, flush=True)
            if (failures := failures + 1) >= 3:
                return 1
            delay = 60
        time.sleep(delay)
def wait(path, timeout):
    deadline = time.monotonic() + timeout
    while not ((f := Path(path)).is_file() and f.stat().st_size > 0):
        if time.monotonic() >= deadline:
            return 1
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    return 0
def probe(bucket, region, timeout):
    print(json.dumps({"proxy_env": (proxies := [n for n in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "no_proxy", "NO_PROXY") if os.environ.get(n)])}))
    modes = ["direct", "proxy"] if any(n.lower() in ("http_proxy", "https_proxy", "all_proxy") for n in proxies) else ["direct"]
    for host in (f"{bucket}.oss-{region}-internal.aliyuncs.com", f"{bucket}.oss-{region}.aliyuncs.com"):
        ips, lat = [], None
        with contextlib.suppress(OSError):
            ips = sorted({i[4][0] for i in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})
        with contextlib.suppress(OSError):
            t0 = time.monotonic()
            with socket.create_connection((host, 443), timeout=timeout):
                lat = round((time.monotonic() - t0) * 1000, 2)
        for mode in modes:
            status, body = None, b""
            try:
                with urllib.request.build_opener(urllib.request.ProxyHandler({} if mode == "direct" else None)).open(f"https://{host}/", timeout=timeout) as r:
                    status, body = r.status, r.read()
            except urllib.error.HTTPError as exc:
                status, body = exc.code, exc.read()
            except (OSError, ValueError):
                pass
            print(json.dumps({"host": host, "mode": mode, "ips": ips, "tcp_ms": lat, "http_status": status, "reachable": status == 403 and b"<Code>AccessDenied</Code>" in body}))
    return 0
def main(argv=None):
    subs = (parser := argparse.ArgumentParser(description=__doc__)).add_subparsers(dest="command", required=True)
    for name, opts in (("issue", (("--source", {}), ("--ak-env", {"default": "LDMRL_OSS_ACCESS_KEY_ID"}), ("--sk-env", {"default": "LDMRL_OSS_ACCESS_KEY_SECRET"}), ("--role-arn", {}), ("--bucket", {}), ("--prefix", {}), ("--no-policy", {"action": "store_true"}), ("--duration", {"type": int, "default": 3600}), ("--session-name", {"default": "ldmrl-oss"}), ("--sts-endpoint", {"default": "sts.aliyuncs.com"}), ("--sandbox-path", {"default": "/dev/shm/ldmrl-oss.json"}), ("--cli-bin", {"default": "delta-cli"}), ("--refresh-every", {"type": int}))), ("wait", (("path", {}), ("--timeout", {"type": float, "default": 300}))), ("probe", (("--bucket", {"required": True}), ("--region", {"default": "cn-beijing"}), ("--timeout", {"type": float, "default": 5})))):
        sp = subs.add_parser(name)
        for fl, kw in opts:
            sp.add_argument(fl, **kw)
    g = subs.choices["issue"].add_mutually_exclusive_group(required=True)
    for fl in ("--out", "--sandbox"):
        g.add_argument(fl)
    args, prev = parser.parse_args(argv), None
    try:
        prev = signal.signal(signal.SIGTERM, lambda _s, _f: sys.exit(143)) if args.command == "issue" else None
        return {"issue": lambda: issue(args), "wait": lambda: wait(args.path, args.timeout), "probe": lambda: probe(args.bucket, args.region, args.timeout)}[args.command]()
    except Exception as exc:
        print(f"error: {exc if isinstance(exc, (ValueError, FileNotFoundError, RuntimeError)) else type(exc).__name__}", file=sys.stderr)
        return 1
    finally:
        prev is not None and signal.signal(signal.SIGTERM, prev)
if __name__ == "__main__":
    sys.exit(main())

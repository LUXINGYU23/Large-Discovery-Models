#!/usr/bin/env python3
"""Issue object-storage credentials and check endpoint reachability."""
import argparse
import base64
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
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path


def pe(value):
    return urllib.parse.quote(str(value), safe="~")


def string_to_sign(params):
    query = "&".join(f"{pe(k)}={pe(v)}" for k, v in sorted(params.items()))
    return "GET&%2F&" + pe(query)


def policy(bucket, prefix):
    prefix = prefix.strip("/")
    if not bucket or not prefix or "*" in bucket + prefix or "?" in bucket + prefix:
        raise ValueError("bucket and prefix must be nonempty and contain no wildcards")
    return {"Version": "1", "Statement": [
        {"Effect": "Allow", "Action": ["oss:GetObject", "oss:PutObject", "oss:DeleteObject",
                                        "oss:AbortMultipartUpload", "oss:ListParts"],
         "Resource": [f"acs:oss:*:*:{bucket}/{prefix}/*"]},
        {"Effect": "Allow", "Action": ["oss:ListObjects"], "Resource": [f"acs:oss:*:*:{bucket}"],
         "Condition": {"StringLike": {"oss:Prefix": [f"{prefix}/*"]}}},
    ]}


def load_source(args):
    if args.source:
        data = json.loads(Path(args.source).expanduser().read_text())
    elif os.environ.get(args.ak_env) and os.environ.get(args.sk_env):
        data = {"access_key_id": os.environ[args.ak_env], "access_key_secret": os.environ[args.sk_env]}
    else:
        data = json.loads((Path.home() / ".config/ldm-rl/aliyun_oss.json").read_text())
    result = {key: data[key] for key in ("access_key_id", "access_key_secret")}
    if not all(result.values()):
        raise ValueError("source credentials must be nonempty")
    return result


def assume_role(args, source):
    params = {"Action": "AssumeRole", "Version": "2015-04-01", "Format": "JSON",
              "RoleArn": args.role_arn, "RoleSessionName": args.session_name,
              "DurationSeconds": str(args.duration), "AccessKeyId": source["access_key_id"],
              "SignatureMethod": "HMAC-SHA1", "SignatureVersion": "1.0",
              "SignatureNonce": str(uuid.uuid4()),
              "Timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if not args.no_policy:
        params["Policy"] = json.dumps(policy(args.bucket, args.prefix), separators=(",", ":"))
    signature = hmac.new((source["access_key_secret"] + "&").encode(),
                         string_to_sign(params).encode(), hashlib.sha1).digest()
    params["Signature"] = base64.b64encode(signature).decode()
    query = "&".join(f"{pe(k)}={pe(v)}" for k, v in sorted(params.items()))
    try:
        with urllib.request.urlopen(f"https://{args.sts_endpoint}/?{query}", timeout=10) as response:
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        try:
            error = json.load(exc)
            fields = {k: error.get(k) for k in ("Code", "Message", "RequestId")}
            message = json.dumps(fields)
            for secret in source.values():
                message = message.replace(secret, "[redacted]")
            raise RuntimeError(f"AssumeRole failed: {message}") from None
        except (ValueError, TypeError):
            raise RuntimeError(f"AssumeRole failed: HTTP {exc.code}") from None
    creds = data["Credentials"]
    return {"access_key_id": creds["AccessKeyId"], "access_key_secret": creds["AccessKeySecret"],
            "security_token": creds["SecurityToken"], "expiration": creds["Expiration"]}


def write_credentials(args, payload):
    target = Path(args.out).expanduser() if args.out else None
    fd, name = tempfile.mkstemp(dir=target.parent if target else None, prefix=".oss-credentials-")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(payload, stream)
        if target:
            os.replace(name, target)
        else:
            tmp_remote = args.sandbox_path + ".tmp"
            commands = [
                [args.cli_bin, "sandbox", "write", args.sandbox, "--path", tmp_remote,
                 "--source", name, "--mode", "600"],
                [args.cli_bin, "sandbox", "run", args.sandbox, "--format", "json", "--timeout", "30",
                 "--command", f"mv -f {shlex.quote(tmp_remote)} {shlex.quote(args.sandbox_path)}"],
            ]
            for command in commands:
                result = subprocess.run(command, capture_output=True, text=True, check=False)
                try:
                    envelope = json.loads(result.stdout)
                    ok = bool(envelope.get("ok"))
                    if ok and command[2] == "run":
                        ok = (envelope.get("data") or {}).get("exit_code") == 0
                except (ValueError, AttributeError):
                    ok = False
                if result.returncode or not ok:
                    raise RuntimeError("sandbox credential transfer failed")
    finally:
        Path(name).unlink(missing_ok=True)


def issue(args):
    if args.refresh_every is not None and not args.role_arn:
        raise ValueError("--refresh-every requires --role-arn")
    if args.role_arn:
        if args.duration < 900:
            raise ValueError("duration must be at least 900 seconds")
        if args.refresh_every is not None and (args.refresh_every <= 0 or args.duration - args.refresh_every < 900):
            raise ValueError("refresh interval must be positive and leave at least 900 seconds")
        if not args.no_policy and (not args.bucket or not args.prefix):
            raise ValueError("--bucket and --prefix are required for the scoped policy")
    source = load_source(args)

    def refresh():
        payload = assume_role(args, source) if args.role_arn else source
        write_credentials(args, payload)
        print(f"refreshed {args.out or args.sandbox_path}, mode={'sts' if args.role_arn else 'static'}, "
              f"expires={payload.get('expiration') or 'none'}", flush=True)

    if args.refresh_every is None:
        refresh()
        return 0
    failures = 0
    while True:
        try:
            refresh()
            failures, delay = 0, args.refresh_every
        except Exception:
            failures += 1
            print("credential refresh failed", file=sys.stderr, flush=True)
            if failures >= 3:
                return 1
            delay = 60
        time.sleep(delay)


def wait(path, timeout):
    deadline = time.monotonic() + timeout
    while True:
        file = Path(path)
        if file.is_file() and file.stat().st_size > 0:
            return 0
        if time.monotonic() >= deadline:
            return 1
        time.sleep(min(1, max(0, deadline - time.monotonic())))


def probe(bucket, region, timeout):
    proxy_names = [name for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                                      "ALL_PROXY", "no_proxy", "NO_PROXY") if os.environ.get(name)]
    print(json.dumps({"proxy_env": proxy_names}))
    for suffix in (f"oss-{region}-internal.aliyuncs.com", f"oss-{region}.aliyuncs.com"):
        host = f"{bucket}.{suffix}"
        try:
            ips = sorted({item[4][0] for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})
        except OSError:
            ips = []
        latency = None
        try:
            start = time.monotonic()
            with socket.create_connection((host, 443), timeout=timeout):
                latency = round((time.monotonic() - start) * 1000, 2)
        except OSError:
            pass
        has_proxy = any(name.lower() in ("http_proxy", "https_proxy", "all_proxy") for name in proxy_names)
        for mode in (["direct", "proxy"] if has_proxy else ["direct"]):
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}) if mode == "direct"
                                                 else urllib.request.ProxyHandler())
            status, body = None, b""
            try:
                with opener.open(f"https://{host}/", timeout=timeout) as response:
                    status, body = response.status, response.read()
            except urllib.error.HTTPError as exc:
                status, body = exc.code, exc.read()
            except (OSError, ValueError):
                pass
            print(json.dumps({"host": host, "mode": mode, "ips": ips, "tcp_ms": latency,
                              "http_status": status,
                              "reachable": status == 403 and b"<Code>AccessDenied</Code>" in body}))
    return 0


def _terminate(signum, frame):
    raise SystemExit(143)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("issue")
    p.add_argument("--source")
    p.add_argument("--ak-env", default="LDMRL_OSS_ACCESS_KEY_ID")
    p.add_argument("--sk-env", default="LDMRL_OSS_ACCESS_KEY_SECRET")
    p.add_argument("--role-arn")
    p.add_argument("--bucket")
    p.add_argument("--prefix")
    p.add_argument("--no-policy", action="store_true")
    p.add_argument("--duration", type=int, default=3600)
    p.add_argument("--session-name", default="ldmrl-oss")
    p.add_argument("--sts-endpoint", default="sts.aliyuncs.com")
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--out")
    out.add_argument("--sandbox")
    p.add_argument("--sandbox-path", default="/dev/shm/ldmrl-oss.json")
    p.add_argument("--cli-bin", default="delta-cli")
    p.add_argument("--refresh-every", type=int)
    p = subs.add_parser("wait")
    p.add_argument("path")
    p.add_argument("--timeout", type=float, default=300)
    p = subs.add_parser("probe")
    p.add_argument("--bucket", required=True)
    p.add_argument("--region", default="cn-beijing")
    p.add_argument("--timeout", type=float, default=5)
    args = parser.parse_args(argv)
    try:
        if args.command == "issue":
            previous = signal.signal(signal.SIGTERM, _terminate)
            try:
                return issue(args)
            finally:
                signal.signal(signal.SIGTERM, previous)
        if args.command == "wait":
            return wait(args.path, args.timeout)
        return probe(args.bucket, args.region, args.timeout)
    except Exception as exc:
        # Avoid exception strings that may contain request URLs or credentials.
        if isinstance(exc, (ValueError, FileNotFoundError, RuntimeError)):
            print(f"error: {exc}", file=sys.stderr)
        else:
            print(f"error: {type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

import base64
import hashlib
import io
import json
import os
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from ldm_rl._util import append_no_proxy, atomic_write

from .base import key_path


def _is_not_found(exc: Exception) -> bool:
    if isinstance(exc, (KeyError, FileNotFoundError)):
        return True
    resp = getattr(exc, "response", None)
    code = (resp.get("Error") or {}).get("Code") if isinstance(resp, dict) else None
    return code in ("404", "NoSuchKey", "NotFound")


def _mtime_ge(candidate, baseline) -> bool:
    if candidate is None or baseline is None:
        return True
    if isinstance(candidate, datetime) and isinstance(baseline, datetime):
        if (candidate.tzinfo is None) != (baseline.tzinfo is None):
            candidate = candidate.replace(tzinfo=UTC) if candidate.tzinfo is None else candidate
            baseline = baseline.replace(tzinfo=UTC) if baseline.tzinfo is None else baseline
    return candidate >= baseline


def _content_md5(request, **_):
    body = request.body.encode() if isinstance(request.body, str) else request.body
    request.headers["Content-MD5"] = base64.b64encode(hashlib.md5(body).digest()).decode()

def _json_provider(path):
    from botocore.credentials import CredentialProvider, Credentials, RefreshableCredentials
    class JsonFileProvider(CredentialProvider):
        METHOD = "ldmrl-credentials-file"
        def _read(self):
            d = json.loads(Path(path).expanduser().read_text())
            return {"access_key": d["access_key_id"], "secret_key": d["access_key_secret"], "token": d.get("security_token"), "expiry_time": d.get("expiration")}
        def load(self):
            m = self._read()
            return RefreshableCredentials.create_from_metadata(m, self._read, self.METHOD) if m["expiry_time"] else Credentials(m["access_key"], m["secret_key"], m["token"], self.METHOD)
    return JsonFileProvider()

class S3Storage:
    def __init__(self, endpoint_url, bucket, prefix="", region=None, access_key_file=None, secret_key_file=None, *,
                 credentials_file=None, access_key_env=None, secret_key_env=None, session_token_env=None,
                 addressing_style=None, bypass_proxy=False, client=None):
        self.bucket, p = bucket, str(key_path(prefix)) if prefix else ""
        self.prefix = "" if p == "." else p.strip("/")
        if addressing_style not in (None, "virtual", "path"):
            raise ValueError("addressing_style must be virtual or path")
        if bool(access_key_file) != bool(secret_key_file) or bool(access_key_env) != bool(secret_key_env) or (session_token_env and not access_key_env):
            raise ValueError("access key and secret key must be provided together")
        if sum(bool(x) for x in (access_key_file, access_key_env, credentials_file)) > 1:
            raise ValueError("credential modes are mutually exclusive")
        if client is None:
            import boto3
            import botocore.session
            from botocore.config import Config
            if bypass_proxy and (host := urlsplit(endpoint_url).hostname):
                append_no_proxy([host])
            cfg = Config(signature_version="s3v4", request_checksum_calculation="when_required", response_checksum_validation="when_required",
                         retries={"max_attempts": 5, "mode": "standard"}, connect_timeout=15, read_timeout=60,
                         **({"s3": {"addressing_style": addressing_style}} if addressing_style else {}))
            kwargs = {"endpoint_url": endpoint_url, "region_name": region, "config": cfg}
            if credentials_file:
                sess = botocore.session.Session()
                sess.get_component("credential_provider").insert_before("env", _json_provider(credentials_file))
                client = sess.create_client("s3", **kwargs)
            else:
                if access_key_file:
                    kwargs.update(aws_access_key_id=Path(access_key_file).expanduser().read_text().strip(), aws_secret_access_key=Path(secret_key_file).expanduser().read_text().strip())
                elif access_key_env:
                    def _env(name):
                        if not (v := os.environ.get(name)):
                            raise KeyError(f"missing or empty environment variable: {name}")
                        return v
                    kwargs.update(aws_access_key_id=_env(access_key_env), aws_secret_access_key=_env(secret_key_env),
                                  **({"aws_session_token": _env(session_token_env)} if session_token_env else {}))
                client = boto3.client("s3", **kwargs)
            client.meta.events.register("before-sign.s3.DeleteObjects", _content_md5)
        self.client = client

    def _list_prefix(self, prefix):
        if prefix:
            key_path(prefix)
        return (self.prefix + "/" if self.prefix else "") + prefix

    _key = lambda self, key: "/".join(part for part in (self.prefix, str(key_path(key)).strip("/")) if part and part != ".")
    read_bytes = lambda self, key: self.client.get_object(Bucket=self.bucket, Key=self._key(key))["Body"].read()
    write_bytes = lambda self, key, data: self.client.put_object(Bucket=self.bucket, Key=self._key(key), Body=data)

    def exists(self, key):
        from botocore.exceptions import ClientError
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._key(key))
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def list(self, prefix):
        base = self.prefix + "/" if self.prefix else ""
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self._list_prefix(prefix))
        return sorted(obj["Key"][len(base):] for page in pages for obj in page.get("Contents", []) if not obj["Key"].endswith("/"))

    def put_tree(self, prefix, local_dir, plain=()):
        import zstandard
        local_dir, buf = Path(local_dir), io.BytesIO()
        with zstandard.ZstdCompressor().stream_writer(buf, closefd=False) as comp, tarfile.open(fileobj=comp, mode="w|") as arch:
            for path in sorted(local_dir.rglob("*")):
                arch.add(path, arcname=path.relative_to(local_dir).as_posix(), recursive=False)
        for name in plain:
            if (path := local_dir.joinpath(*key_path(name).parts)).is_file():
                self.write_bytes(f"{prefix.rstrip('/')}/{name}", path.read_bytes())
        self.write_bytes(f"{prefix.rstrip('/')}/_tree.tar.zst", buf.getvalue())

    def get_tree(self, prefix, local_dir):
        clean = str(key_path(prefix)).strip("/")
        dest = Path(local_dir)
        dest.mkdir(parents=True, exist_ok=True)
        archive_key = f"{clean}/_tree.tar.zst"
        archive_found, archive_lm, missing_exc = False, None, None
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=self._key(archive_key))
        except Exception as exc:  # noqa: BLE001
            if not _is_not_found(exc):
                raise
            missing_exc = exc
        else:
            import zstandard
            archive_found = True
            archive_lm = resp.get("LastModified") if isinstance(resp, dict) else None
            data = resp["Body"].read()
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as stream, tarfile.open(fileobj=stream, mode="r|") as arch:
                arch.extractall(dest, filter="data")
        plain_applied = 0
        if hasattr(self.client, "get_paginator"):
            base = self.prefix + "/" if self.prefix else ""
            dir_prefix = clean + "/"
            pages = self.client.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket,
                Prefix=self._list_prefix(dir_prefix),
            )
            for page in pages:
                for obj in page.get("Contents", []):
                    full_key = obj["Key"]
                    if full_key.endswith("/"):
                        continue
                    rel_key = full_key[len(base):]
                    if not rel_key.startswith(dir_prefix):
                        continue
                    rel_name = rel_key[len(dir_prefix):]
                    if not rel_name or "/" in rel_name or rel_name == "_tree.tar.zst":
                        continue
                    obj_lm = obj.get("LastModified")
                    if not archive_found or _mtime_ge(obj_lm, archive_lm):
                        safe_rel = key_path(rel_name)
                        atomic_write(dest.joinpath(*safe_rel.parts), self.read_bytes(rel_key))
                        plain_applied += 1
        if not archive_found and plain_applied == 0 and missing_exc is not None:
            raise missing_exc

    def delete_tree(self, prefix):
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self._list_prefix(prefix.rstrip("/") + "/"))
        keys = [obj["Key"] for page in pages for obj in page.get("Contents", [])] + ([self._key(prefix)] if self.exists(prefix) else [])
        for start in range(0, len(keys), 1000):
            resp = self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": [{"Key": k} for k in keys[start:start + 1000]], "Quiet": True})
            if resp.get("Errors"):
                raise RuntimeError(f"delete_objects failed for {len(resp['Errors'])} keys: {resp['Errors'][:3]}")

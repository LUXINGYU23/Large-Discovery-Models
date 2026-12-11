import base64
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path
from urllib.parse import urlsplit

from .base import key_path


def _content_md5(request, **_):
    body = request.body.encode() if isinstance(request.body, str) else request.body
    request.headers["Content-MD5"] = base64.b64encode(hashlib.md5(body).digest()).decode()


def _json_provider(path):
    from botocore.credentials import CredentialProvider, Credentials, RefreshableCredentials

    class JsonFileProvider(CredentialProvider):
        METHOD = "ldmrl-credentials-file"

        def _read(self):
            data = json.loads(Path(path).expanduser().read_text())
            return {"access_key": data["access_key_id"], "secret_key": data["access_key_secret"],
                    "token": data.get("security_token"), "expiry_time": data.get("expiration")}

        def load(self):
            metadata = self._read()
            if not metadata["expiry_time"]:
                return Credentials(metadata["access_key"], metadata["secret_key"],
                                   metadata["token"], self.METHOD)
            return RefreshableCredentials.create_from_metadata(metadata, self._read, self.METHOD)

    return JsonFileProvider()


class S3Storage:
    def __init__(self, endpoint_url, bucket, prefix="", region=None, access_key_file=None,
                 secret_key_file=None, *, credentials_file=None, access_key_env=None,
                 secret_key_env=None, session_token_env=None, addressing_style=None,
                 bypass_proxy=False, client=None):
        self.bucket = bucket
        p = str(key_path(prefix)) if prefix else ""
        self.prefix = "" if p == "." else p.strip("/")
        if addressing_style not in (None, "virtual", "path"):
            raise ValueError("addressing_style must be virtual or path")
        if bool(access_key_file) != bool(secret_key_file):
            raise ValueError("access_key_file and secret_key_file must be provided together")
        if bool(access_key_env) != bool(secret_key_env) or (session_token_env and not access_key_env):
            raise ValueError("access_key_env and secret_key_env must be provided together")
        if sum(bool(x) for x in (access_key_file, access_key_env, credentials_file)) > 1:
            raise ValueError("credential modes are mutually exclusive")
        if client is None:
            import boto3
            import botocore.session
            from botocore.config import Config

            if bypass_proxy:
                host = urlsplit(endpoint_url).hostname
                existing = (os.environ.get("NO_PROXY", "") + "," + os.environ.get("no_proxy", "")).split(",")
                merged = ",".join(dict.fromkeys(x.strip() for x in (*existing, host) if x and x.strip()))
                for name in ("NO_PROXY", "no_proxy"):
                    os.environ[name] = merged
            config = Config(signature_version="s3v4", request_checksum_calculation="when_required",
                            response_checksum_validation="when_required",
                            retries={"max_attempts": 5, "mode": "standard"},
                            connect_timeout=15, read_timeout=60,
                            **({"s3": {"addressing_style": addressing_style}} if addressing_style else {}))
            kwargs = {"endpoint_url": endpoint_url, "region_name": region, "config": config}
            if credentials_file:
                session = botocore.session.Session()
                session.get_component("credential_provider").insert_before("env", _json_provider(credentials_file))
                client = session.create_client("s3", **kwargs)
            else:
                if access_key_file:
                    kwargs.update(aws_access_key_id=Path(access_key_file).expanduser().read_text().strip(),
                                  aws_secret_access_key=Path(secret_key_file).expanduser().read_text().strip())
                elif access_key_env:
                    def env(name):
                        value = os.environ.get(name)
                        if not value:
                            raise KeyError(f"missing or empty environment variable: {name}")
                        return value
                    kwargs.update(aws_access_key_id=env(access_key_env), aws_secret_access_key=env(secret_key_env))
                    if session_token_env:
                        kwargs["aws_session_token"] = env(session_token_env)
                client = boto3.client("s3", **kwargs)
            client.meta.events.register("before-sign.s3.DeleteObjects", _content_md5)
        self.client = client

    def _list_prefix(self, prefix):
        if prefix:
            key_path(prefix)
        return (self.prefix + "/" if self.prefix else "") + prefix

    def _key(self, key):
        return "/".join(part for part in (self.prefix, str(key_path(key)).strip("/")) if part and part != ".")

    def exists(self, key):
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=self._key(key))
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def read_bytes(self, key):
        return self.client.get_object(Bucket=self.bucket, Key=self._key(key))["Body"].read()

    def write_bytes(self, key, data):
        self.client.put_object(Bucket=self.bucket, Key=self._key(key), Body=data)

    def list(self, prefix):
        base = self.prefix + "/" if self.prefix else ""
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self._list_prefix(prefix))
        return sorted(obj["Key"][len(base):] for page in pages for obj in page.get("Contents", [])
                      if not obj["Key"].endswith("/"))

    def put_tree(self, prefix, local_dir, plain=()):
        import zstandard

        local_dir = Path(local_dir)
        buffer = io.BytesIO()
        with zstandard.ZstdCompressor().stream_writer(buffer, closefd=False) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                for path in sorted(local_dir.rglob("*")):
                    archive.add(path, arcname=path.relative_to(local_dir).as_posix(), recursive=False)
        for name in plain:
            path = local_dir.joinpath(*key_path(name).parts)
            if path.is_file():
                self.write_bytes(f"{prefix.rstrip('/')}/{name}", path.read_bytes())
        self.write_bytes(f"{prefix.rstrip('/')}/_tree.tar.zst", buffer.getvalue())

    def get_tree(self, prefix, local_dir):
        import zstandard

        data = self.read_bytes(f"{prefix.rstrip('/')}/_tree.tar.zst")
        dest = Path(local_dir)
        dest.mkdir(parents=True, exist_ok=True)
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                archive.extractall(dest, filter="data")

    def delete_tree(self, prefix):
        base = prefix.rstrip("/") + "/"
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self._list_prefix(base))
        keys = [obj["Key"] for page in pages for obj in page.get("Contents", [])]
        if self.exists(prefix):
            keys.append(self._key(prefix))
        for start in range(0, len(keys), 1000):
            resp = self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": [
                {"Key": key} for key in keys[start:start + 1000]
            ], "Quiet": True})
            if resp.get("Errors"):
                raise RuntimeError(f"delete_objects failed for {len(resp['Errors'])} keys: {resp['Errors'][:3]}")

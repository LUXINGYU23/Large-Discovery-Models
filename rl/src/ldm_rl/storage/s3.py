import io
import tarfile
from pathlib import Path

from .base import key_path


class S3Storage:
    def __init__(self, endpoint_url, bucket, prefix="", region=None, access_key_file=None,
                 secret_key_file=None, *, client=None):
        self.bucket = bucket
        self.prefix = str(key_path(prefix)).strip("/.")
        if client is None:
            import boto3

            client = boto3.client(
                "s3", endpoint_url=endpoint_url, region_name=region,
                aws_access_key_id=Path(access_key_file).read_text().strip() if access_key_file else None,
                aws_secret_access_key=Path(secret_key_file).read_text().strip() if secret_key_file else None,
            )
        self.client = client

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
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self._key(prefix))
        return sorted(obj["Key"][len(base):] for page in pages for obj in page.get("Contents", []))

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
        keys = [key for key in self.list(base)]
        if self.exists(prefix):
            keys.append(prefix)
        for start in range(0, len(keys), 1000):
            self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": [
                {"Key": self._key(key)} for key in keys[start:start + 1000]
            ]})

import base64
import datetime
import hashlib
import json
from types import SimpleNamespace

import pytest

from ldm_rl.storage import S3Storage

pytest.importorskip("boto3")
AWSResponse = pytest.importorskip("botocore.awsrequest").AWSResponse
RefreshableCredentials = pytest.importorskip("botocore.credentials").RefreshableCredentials


def make_store(**kwargs):
    return S3Storage("https://oss-example.invalid", "example-bucket", region="example-region", **kwargs)


def test_requests_and_default_style(monkeypatch):
    monkeypatch.setenv("TEST_AK", "example-access")
    monkeypatch.setenv("TEST_SK", "example-secret")
    store = make_store(access_key_env="TEST_AK", secret_key_env="TEST_SK", addressing_style="virtual")
    seen = []

    class Raw:
        def stream(self, amt=None, decode_content=False):
            yield b"<DeleteResult/>"

    def capture(request, **kwargs):
        seen.append(request)
        return AWSResponse(request.url, 200, {}, Raw())

    store.client.meta.events.register("before-send.s3", capture)
    store.write_bytes("file", b"data")
    store.client.delete_objects(Bucket=store.bucket, Delete={"Objects": [{"Key": "file"}]})
    put, delete = seen
    assert put.url.startswith("https://example-bucket.oss-example.invalid/")
    assert put.headers["Authorization"].startswith(b"AWS4-HMAC-SHA256")
    assert b"aws-chunked" not in put.headers.get("Content-Encoding", b"")
    assert "x-amz-trailer" not in put.headers
    body = delete.body.encode() if isinstance(delete.body, str) else delete.body
    assert delete.headers["Content-MD5"].decode() == base64.b64encode(hashlib.md5(body).digest()).decode()
    default = make_store(access_key_env="TEST_AK", secret_key_env="TEST_SK")
    assert default.client.meta.config.s3 is None


def test_credentials_modes_and_validation(tmp_path, monkeypatch):
    ak, sk = tmp_path / "ak", tmp_path / "sk"
    ak.write_text(" file-ak \n")
    sk.write_text(" file-sk \n")
    store = make_store(access_key_file=str(ak), secret_key_file=str(sk))
    assert store.client._request_signer._credentials.access_key == "file-ak"
    monkeypatch.setenv("AK_TEST", "env-ak")
    monkeypatch.setenv("SK_TEST", "env-sk")
    monkeypatch.setenv("TOKEN_TEST", "token")
    store = make_store(access_key_env="AK_TEST", secret_key_env="SK_TEST", session_token_env="TOKEN_TEST")
    assert store.client._request_signer._credentials.token == "token"
    file = tmp_path / "creds.json"
    file.write_text(json.dumps({"access_key_id": "json-ak", "access_key_secret": "json-sk"}))
    store = make_store(credentials_file=str(file))
    assert store.client._request_signer._credentials.access_key == "json-ak"
    for kwargs in ({"access_key_file": str(ak)}, {"access_key_env": "AK_TEST"},
                   {"session_token_env": "TOKEN_TEST"},
                   {"credentials_file": str(file), "access_key_env": "AK_TEST", "secret_key_env": "SK_TEST"},
                   {"addressing_style": "bad"}):
        with pytest.raises(ValueError):
            make_store(**kwargs)
    with pytest.raises(KeyError, match="MISSING_TEST"):
        make_store(access_key_env="MISSING_TEST", secret_key_env="SK_TEST")


def test_refreshable_file(tmp_path):
    file = tmp_path / "creds.json"
    def write(key, minutes):
        expires = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=minutes)).isoformat()
        file.write_text(json.dumps({"access_key_id": key, "access_key_secret": "secret",
                                    "security_token": "token", "expiration": expires}))
    write("old", 5)
    store = make_store(credentials_file=str(file))
    credentials = store.client._request_signer._credentials
    assert isinstance(credentials, RefreshableCredentials)
    write("new", 60)
    assert credentials.get_frozen_credentials().access_key == "new"


def test_list_and_delete():
    class Client:
        def __init__(self):
            self.prefixes = []
            self.contents = []
            self.deletes = []
            self.errors = []
        def get_paginator(self, name):
            return self
        def paginate(self, **kwargs):
            self.prefixes.append(kwargs["Prefix"])
            return [{"Contents": [{"Key": k} for k in self.contents]}]
        def head_object(self, **kwargs):
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        def delete_objects(self, **kwargs):
            self.deletes.append(kwargs)
            return {"Errors": self.errors}
    client = Client()
    store = make_store(prefix=".foo", client=client)
    assert store.list("") == []
    assert store.list("tree/") == []
    assert client.prefixes == [".foo/", ".foo/tree/"]
    store.delete_tree("tree")
    assert not client.deletes
    client.contents = [".foo/tree/x"]
    client.errors = [{"Code": "Denied"}]
    with pytest.raises(RuntimeError):
        store.delete_tree("tree")
    assert client.deletes[0]["Delete"]["Quiet"] is True
    with pytest.raises(ValueError):
        store.list("../escape")
    with pytest.raises(ValueError):
        store.delete_tree("")


def test_bypass_proxy_and_injected_client(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "one, two")
    monkeypatch.setenv("no_proxy", "two,three")
    monkeypatch.setenv("AK_TEST", "ak")
    monkeypatch.setenv("SK_TEST", "sk")
    make_store(access_key_env="AK_TEST", secret_key_env="SK_TEST", bypass_proxy=True)
    assert __import__("os").environ["NO_PROXY"] == "one,two,three,oss-example.invalid"
    assert __import__("os").environ["no_proxy"] == __import__("os").environ["NO_PROXY"]
    client = SimpleNamespace()
    assert make_store(client=client, bypass_proxy=True).client is client


def test_directory_markers_are_hidden_and_deleted_raw():
    class Client:
        def __init__(self):
            self.objects = {".foo/tree/", ".foo/tree/sub/", ".foo/tree/sub/file", ".foo/tree2/keep"}
            self.batches = []
        def get_paginator(self, name):
            return self
        def paginate(self, **kwargs):
            return [{"Contents": [{"Key": key} for key in sorted(self.objects)
                                  if key.startswith(kwargs["Prefix"])]}]
        def head_object(self, **kwargs):
            from botocore.exceptions import ClientError
            if kwargs["Key"] not in self.objects:
                raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
            return {}
        def delete_objects(self, **kwargs):
            keys = [obj["Key"] for obj in kwargs["Delete"]["Objects"]]
            self.batches.append(keys)
            self.objects.difference_update(keys)
            return {}
    client = Client()
    store = make_store(prefix=".foo", client=client)
    assert store.list("tree/") == ["tree/sub/file"]
    store.delete_tree("tree")
    assert set(client.batches[0]) == {".foo/tree/", ".foo/tree/sub/", ".foo/tree/sub/file"}
    assert client.objects == {".foo/tree2/keep"}
    assert store.list("") == ["tree2/keep"]


def test_open_storage_forwards_deployment_credentials(tmp_path, monkeypatch):
    from ldm_rl._util import open_storage
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    ak, sk = tmp_path / "ak", tmp_path / "sk"
    ak.write_text("file-ak")
    sk.write_text("file-sk")
    config = {"backend": "s3", "endpoint_url": "https://oss-example.invalid", "bucket": "example-bucket", "region": "example-region"}
    store = open_storage({**config, "access_key_file": str(ak), "secret_key_file": str(sk)}, tmp_path)
    assert store.client._request_signer._credentials.access_key == "file-ak"
    monkeypatch.setenv("CUSTOM_AK", "env-ak")
    monkeypatch.setenv("CUSTOM_SK", "env-sk")
    monkeypatch.setenv("CUSTOM_TOKEN", "token")
    store = open_storage({**config, "access_key_env": "CUSTOM_AK", "secret_key_env": "CUSTOM_SK", "session_token_env": "CUSTOM_TOKEN"}, tmp_path)
    credentials = store.client._request_signer._credentials
    assert (credentials.access_key, credentials.secret_key, credentials.token) == ("env-ak", "env-sk", "token")

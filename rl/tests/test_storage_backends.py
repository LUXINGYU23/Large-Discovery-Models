import json
import os
import shutil
import uuid

import pytest

from ldm_rl.storage import LocalStorage, S3Storage


@pytest.fixture(params=["local", "s3", "s3cfg"])
def storage(request, tmp_path):
    if request.param == "local":
        yield LocalStorage(tmp_path / "data")
        return
    if request.param == "s3cfg":
        raw = os.environ.get("LDMRL_TEST_S3_CONFIG")
        if not raw:
            pytest.skip("LDMRL_TEST_S3_CONFIG is not configured")
        config = json.loads(raw)
        if "test" not in config.get("prefix", "").lower():
            pytest.fail("S3 test configuration prefix must contain test")
        pytest.importorskip("boto3")
        pytest.importorskip("zstandard")
        config["prefix"] = config["prefix"].rstrip("/") + "/pytest-" + uuid.uuid4().hex
        store = S3Storage(**config)
        yield store
        store.delete_tree("tree")
        store.delete_tree("tree2")
        store.delete_tree("snapshots")
        return
    endpoint = os.environ.get("LDMRL_TEST_S3")
    if not endpoint:
        pytest.skip("LDMRL_TEST_S3 is not configured")
    boto3 = pytest.importorskip("boto3")
    pytest.importorskip("zstandard")
    client = boto3.client("s3", endpoint_url=endpoint, region_name="us-east-1",
                          aws_access_key_id="ldmrl-dev", aws_secret_access_key="ldmrl-dev-secret")
    bucket = "ldmrl-store-tests"
    existing = [item["Name"] for item in client.list_buckets()["Buckets"]]
    if bucket not in existing:
        client.create_bucket(Bucket=bucket)
    store = S3Storage(endpoint, bucket, prefix="tests", client=client)
    store.delete_tree("tree")
    yield store
    store.delete_tree("tree")


def test_tree_roundtrip_and_direct_files(storage, tmp_path):
    source = tmp_path / "source"
    (source / "nested").mkdir(parents=True)
    (source / "record.json").write_bytes(b'{"x": 1}\n')
    (source / "nested" / "raw.bin").write_bytes(bytes(range(256)))
    storage.put_tree("tree", source, plain=("record.json",))
    assert storage.read_bytes("tree/record.json") == b'{"x": 1}\n'
    shutil.rmtree(source)
    storage.get_tree("tree", source)
    assert (source / "nested" / "raw.bin").read_bytes() == bytes(range(256))
    assert (source / "record.json").read_bytes() == b'{"x": 1}\n'
    storage.write_bytes("tree/direct", b"first")
    storage.write_bytes("tree/direct", b"second")
    assert storage.read_bytes("tree/direct") == b"second"
    assert "tree/direct" in storage.list("tree/")
    storage.delete_tree("tree")
    assert not storage.exists("tree/direct")


def test_local_same_directory_is_noop(tmp_path):
    store = LocalStorage(tmp_path)
    store.write_bytes("a/file", b"original")
    store.put_tree("a", tmp_path / "a")
    store.get_tree("a", tmp_path / "a")
    assert store.read_bytes("a/file") == b"original"


def test_migrated_snapshot_is_discoverable(storage, tmp_path):
    from ldm_rl.index import SqliteIndex, rebuild_index

    folder = tmp_path / "old-snapshot"
    (folder / "private").mkdir(parents=True)
    (folder / "meta.json").write_text('{"case_id":"case","gp_available":true}')
    (folder / "private" / "incumbent.json").write_text('{}')
    prefix = "snapshots/case/old/r1"
    storage.put_tree(prefix, folder, plain=tuple(p.relative_to(folder).as_posix()
                                                for p in folder.rglob("*") if p.is_file()))
    idx = SqliteIndex(tmp_path / "index.sqlite")
    assert rebuild_index(storage, idx, "old")["snapshots"] == 1
    assert idx.query("snapshots", {"snapshot_id": "case/old/r1"})[0]["gp_available"] == 1
    storage.delete_tree("snapshots/case/old/r1")


def test_prefix_isolation(storage, tmp_path):
    storage.write_bytes("tree/x", b"inside")
    storage.write_bytes("tree2/x", b"sibling")
    storage.delete_tree("tree")
    assert storage.read_bytes("tree2/x") == b"sibling"
    if isinstance(storage, S3Storage):
        sibling = storage.prefix + "-sibling/x"
        storage.client.put_object(Bucket=storage.bucket, Key=sibling, Body=b"outside")
        try:
            assert all("sibling" not in key for key in storage.list(""))
        finally:
            storage.client.delete_object(Bucket=storage.bucket, Key=sibling)
    else:
        sibling = LocalStorage(tmp_path / "other")
        sibling.write_bytes("outside", b"outside")
        assert "outside" not in storage.list("")
    storage.delete_tree("tree2")

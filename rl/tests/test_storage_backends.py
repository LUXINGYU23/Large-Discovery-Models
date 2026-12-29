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
    subprefix = "pytest-" + uuid.uuid4().hex
    if request.param == "s3cfg":
        raw = os.environ.get("LDMRL_TEST_S3_CONFIG")
        if not raw:
            pytest.skip("LDMRL_TEST_S3_CONFIG is not configured")
        config = json.loads(raw)
        if "test" not in config.get("prefix", "").lower():
            pytest.fail("S3 test configuration prefix must contain test")
        pytest.importorskip("boto3")
        pytest.importorskip("zstandard")
        parent_prefix = config["prefix"].rstrip("/")
        config["prefix"] = parent_prefix + "/" + subprefix
        store = S3Storage(**config)
        parent = S3Storage(config["endpoint_url"], config["bucket"], prefix=parent_prefix, client=store.client)
    else:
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
        parent = S3Storage(endpoint, bucket, prefix="tests", client=client)
        store = S3Storage(endpoint, bucket, prefix="tests/" + subprefix, client=client)
    try:
        yield store
    finally:
        parent.delete_tree(subprefix)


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


def test_prefix_isolation(storage):
    root = "iso-" + uuid.uuid4().hex
    subject = root + "/subject"
    if isinstance(storage, S3Storage):
        scoped = S3Storage("https://unused.invalid", storage.bucket,
                           prefix=storage.prefix + "/" + subject, client=storage.client)
    else:
        scoped = LocalStorage(storage.root / subject)
    try:
        scoped.write_bytes("tree/x", b"inside")
        scoped.write_bytes("tree2/x", b"sibling")
        storage.write_bytes(root + "/subject-sibling/x", b"outside")
        scoped.delete_tree("tree")
        assert scoped.read_bytes("tree2/x") == b"sibling"
        assert scoped.list("") == ["tree2/x"]
        assert storage.read_bytes(root + "/subject-sibling/x") == b"outside"
    finally:
        storage.delete_tree(root)


def test_s3_put_tree_uploads_archive_before_plain(tmp_path):
    pytest.importorskip("zstandard")
    written: list[str] = []

    class FakeClient:
        def put_object(self, *, Bucket, Key, Body):
            written.append(Key)

    src = tmp_path / "camp"
    (src / "sub").mkdir(parents=True)
    (src / "checkpoint.json").write_text('{"next_round": 2}')
    (src / "run.json").write_text('{"state": "running"}')
    (src / "sub" / "data.bin").write_bytes(b"payload")

    store = S3Storage("https://unused.invalid", "bucket", prefix="pfx", client=FakeClient())
    store.put_tree("campaigns/c1/r1", src, plain=("run.json", "checkpoint.json"))
    assert written == [
        "pfx/campaigns/c1/r1/_tree.tar.zst",
        "pfx/campaigns/c1/r1/run.json",
        "pfx/campaigns/c1/r1/checkpoint.json",
    ]

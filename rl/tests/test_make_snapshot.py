import json
from pathlib import Path

import pytest

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.snapshot.make_snapshot import make_snapshot


def candidate(value):
    return {"model_weights": [1, 1, 1], "model_share": value, "memory": 1, "penetration": 1,
            "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1, "mix_depth": 1, "weather": 0}


def observations():
    return [
        {"candidate_id": "a", "round": 0, "status": "succeeded", "candidate": candidate(0.5),
         "metrics": {"objective": 3.0, "secret_metric": 10}, "private_receipt": {"error": "private detail"}},
        {"candidate_id": "b", "round": 0, "status": "succeeded", "candidate": candidate(1.0),
         "metrics": {"objective": 2.0}, "private_receipt": {"diagnostic": "private detail"}},
        {"candidate_id": "failed", "round": 0, "status": "failed", "candidate": candidate(1.5),
         "metrics": {}, "reason": "scorer_failed", "private_receipt": {"error": "private detail"}},
        {"candidate_id": "future", "round": 1, "status": "succeeded", "candidate": candidate(1.8),
         "metrics": {"objective": -100}},
    ]


def adapter():
    return CaseAdapter(load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml")))


def test_round_snapshot_filters_future_and_private_receipts(tmp_path):
    out = make_snapshot(adapter(), observations(), 1, 20, tmp_path / "case/run/r1")
    history = json.loads((out / "visible/history.json").read_text())["observations"]
    assert [row["candidate_id"] for row in history] == ["a", "b", "failed"]
    assert [row.get("utility") for row in history] == [-3.0, -2.0, None]
    assert history[0]["metrics"] == {"objective": 3.0}
    assert history[2]["reason"] == "scorer_failed"
    assert all("private detail" not in path.read_text() for path in (out / "visible").rglob("*") if path.is_file())
    assert "private detail" in (out / "private/receipts.jsonl").read_text()
    assert json.loads((out / "private/incumbent.json").read_text()) == {"I_t": -2.0, "candidate_id": "b"}
    assert json.loads((out / "private/gp.json").read_text())["available"] is True
    meta = json.loads((out / "meta.json").read_text())
    assert meta["gp_available"] and meta["remaining_evaluations"] == 38 and meta["source_run"] == "run"
    assert make_snapshot(adapter(), [], 1, 20, out) == out
    assert json.loads((out / "visible/history.json").read_text())["observations"] == history


def test_r0_and_insufficient_gp(tmp_path):
    r0 = make_snapshot(adapter(), observations(), 0, 10, tmp_path / "case/run/r0")
    assert json.loads((r0 / "visible/history.json").read_text()) == {"observations": []}
    assert json.loads((r0 / "meta.json").read_text())["source_run"] == "run"
    assert json.loads((r0 / "visible/state.json").read_text())["remaining_evaluations"] == 20
    r1 = make_snapshot(adapter(), observations()[:1], 1, 10, tmp_path / "case/run/r1")
    assert not json.loads((r1 / "meta.json").read_text())["gp_available"]
    assert not json.loads((r1 / "private/gp.json").read_text())["available"]


def test_existing_snapshot_must_have_same_parent(tmp_path):
    out = tmp_path / "case/run--group/r1"
    make_snapshot(adapter(), observations(), 1, 20, out, parent_snapshot_id="case/source/r0")
    assert json.loads((out / "meta.json").read_text())["parent_snapshot_id"] == "case/source/r0"
    assert make_snapshot(adapter(), [], 1, 20, out, parent_snapshot_id="case/source/r0") == out
    with pytest.raises(ValueError, match="different parent"):
        make_snapshot(adapter(), [], 1, 20, out, parent_snapshot_id="case/other/r0")


def test_snapshot_publishes_to_index_and_storage(tmp_path):
    from types import SimpleNamespace

    from ldm_rl.index import SqliteIndex
    from ldm_rl.storage import LocalStorage

    root = tmp_path / "data"
    index = SqliteIndex(root / "index/db.sqlite")
    storage = LocalStorage(root)
    ctx = SimpleNamespace(data_root=root, index=index, storage=storage)
    out = root / "snapshots/dev_d085/run/r1"
    make_snapshot(adapter(), observations(), 1, 20, out, parent_snapshot_id="dev_d085/run/r0", ctx=ctx)
    row = index.query("snapshots")[0]
    assert row["snapshot_id"] == "dev_d085/run/r1"
    assert row["parent_snapshot_id"] == "dev_d085/run/r0"
    assert storage.exists("snapshots/dev_d085/run/r1/meta.json")
    assert not (root / "snapshots/index.jsonl").exists()


def test_shared_s3_and_index_reject_conflicting_parent_across_empty_caches(tmp_path):
    import io
    from types import SimpleNamespace

    botocore_exc = pytest.importorskip("botocore.exceptions")
    pytest.importorskip("zstandard")

    from ldm_rl.index import SqliteIndex
    from ldm_rl.storage import S3Storage

    class MemoryS3Client:
        def __init__(self):
            self.objects = {}

        def head_object(self, Bucket, Key):
            if (Bucket, Key) not in self.objects:
                raise botocore_exc.ClientError({"Error": {"Code": "404"}}, "HeadObject")
            return {}

        def get_object(self, Bucket, Key):
            if (Bucket, Key) not in self.objects:
                raise botocore_exc.ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

        def put_object(self, Bucket, Key, Body):
            self.objects[(Bucket, Key)] = Body if isinstance(Body, bytes) else Body.read()

    storage = S3Storage("http://mem", "bucket", client=MemoryS3Client())
    index = SqliteIndex(tmp_path / "shared-index.sqlite")
    snap_rel = Path("snapshots/dev_d085/run/r1")

    cache1 = tmp_path / "controller-1"
    ctx1 = SimpleNamespace(data_root=cache1, index=index, storage=storage)
    make_snapshot(adapter(), observations()[:2], 1, 20, cache1 / snap_rel,
                  parent_snapshot_id="dev_d085/parent-a/r0", ctx=ctx1)

    # Second controller with empty local cache must not overwrite with a different parent.
    cache2 = tmp_path / "controller-2"
    ctx2 = SimpleNamespace(data_root=cache2, index=index, storage=storage)
    with pytest.raises(ValueError, match="different parent"):
        make_snapshot(adapter(), observations()[:1], 1, 20, cache2 / snap_rel,
                      parent_snapshot_id="dev_d085/parent-b/r0", ctx=ctx2)
    assert not (cache2 / snap_rel / "meta.json").exists()
    assert index.query("snapshots", {"snapshot_id": "dev_d085/run/r1"})[0]["parent_snapshot_id"] == (
        "dev_d085/parent-a/r0"
    )
    remote_history = json.loads(storage.read_bytes("snapshots/dev_d085/run/r1/visible/history.json"))
    assert len(remote_history["observations"]) == 2

    # Even with an empty index, storage-level meta.json blocks conflicting parent overwrite.
    cache3 = tmp_path / "controller-3"
    empty_index = SqliteIndex(tmp_path / "empty-index.sqlite")
    ctx3 = SimpleNamespace(data_root=cache3, index=empty_index, storage=storage)
    with pytest.raises(ValueError, match="different parent"):
        make_snapshot(adapter(), observations()[:1], 1, 20, cache3 / snap_rel,
                      parent_snapshot_id="dev_d085/parent-b/r0", ctx=ctx3)

    # Matching parent on a fresh local cache restores the original 2-observation snapshot from storage.
    cache4 = tmp_path / "controller-4"
    ctx4 = SimpleNamespace(data_root=cache4, index=index, storage=storage)
    restored = make_snapshot(adapter(), observations()[:1], 1, 20, cache4 / snap_rel,
                             parent_snapshot_id="dev_d085/parent-a/r0", ctx=ctx4)
    assert len(json.loads((restored / "visible/history.json").read_text())["observations"]) == 2

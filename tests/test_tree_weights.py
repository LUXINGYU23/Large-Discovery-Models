from ldm_rl.tts.tree_weights import call_weights, leaf_path, share_counts


def test_paths_counts_and_weights_after_filtering():
    nodes = [
        {"node_id": "m1", "parent_node_id": None},
        {"node_id": "m2", "parent_node_id": "m1"},
        {"node_id": "m3", "parent_node_id": "m2"},
        {"node_id": "a", "parent_node_id": "m1"},
        {"node_id": "b", "parent_node_id": "m2"},
        {"node_id": "c", "parent_node_id": "m3"},
    ]
    calls = [
        {"call_id": name, "node_id": node, "seq": seq}
        for name, node, seq in [("m1b", "m1", 1), ("m1a", "m1", 0), ("m2", "m2", 0),
                                ("m3", "m3", 0), ("a", "a", 0), ("b", "b", 0), ("c", "c", 0)]
    ]
    assert leaf_path(nodes, calls, "b") == ["m1a", "m1b", "m2", "b"]
    assert leaf_path(nodes, calls, "c") == ["m1a", "m1b", "m2", "m3", "c"]
    retained = ["a", "b"]
    counts = share_counts(nodes, calls, retained)
    assert counts == {"m1a": 2, "m1b": 2, "m2": 1, "a": 1, "b": 1}
    for call_id in ("m1a", "m1b", "m2"):
        assert sum(1 / counts[call_id] for leaf in retained
                   if call_id in leaf_path(nodes, calls, leaf)) == 1
    assert call_weights(nodes, calls, retained, {"a": 1, "b": 1}) == dict.fromkeys(counts, 1)
    assert call_weights(nodes, calls, retained, {"a": 2, "b": 4}) == {
        "m1a": 3, "m1b": 3, "m2": 4, "a": 2, "b": 4,
    }

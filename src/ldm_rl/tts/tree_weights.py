"""Paths through the recorded research tree and post-filter call weights."""

from collections import Counter, defaultdict


def leaf_path(nodes, calls, leaf_id):
    """Return physical calls from the root through the actual parent to a leaf."""
    by_id = {node["node_id"]: node for node in nodes}
    by_node = defaultdict(list)
    for call in calls:
        by_node[call["node_id"]].append(call)
    chain = []
    node_id = leaf_id
    while node_id is not None:
        node = by_id[node_id]
        chain.append(node_id)
        node_id = node["parent_node_id"]
    return [
        call["call_id"]
        for node_id in reversed(chain)
        for call in sorted(by_node[node_id], key=lambda row: row["seq"])
    ]


def share_counts(nodes, calls, retained_leaf_ids):
    """Count retained paths containing each physical call."""
    nodes, calls = list(nodes), list(calls)
    counts = Counter()
    for leaf_id in retained_leaf_ids:
        counts.update(leaf_path(nodes, calls, leaf_id))
    return dict(counts)


def call_weights(nodes, calls, retained_leaf_ids, omega):
    """Average retained descendant rewards for each physical call."""
    nodes, calls = list(nodes), list(calls)
    totals, counts = defaultdict(float), Counter()
    for leaf_id in retained_leaf_ids:
        for call_id in leaf_path(nodes, calls, leaf_id):
            totals[call_id] += omega[leaf_id]
            counts[call_id] += 1
    return {call_id: total / counts[call_id] for call_id, total in totals.items()}

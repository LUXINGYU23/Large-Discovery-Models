"""Paths through the recorded research tree and post-filter call weights."""

from collections import Counter, defaultdict


def _ancestors(parent_of, leaf_id):
    chain, seen, node_id = [], set(), leaf_id
    while node_id is not None:
        if node_id in seen:
            raise ValueError(f"cycle detected in research tree at {node_id!r}")
        seen.add(node_id)
        chain.append(node_id)
        node_id = parent_of[node_id]
    return chain


def leaf_path(nodes, calls, leaf_id):
    """Return physical calls from the root through the actual parent to a leaf."""
    parent_of = {node["node_id"]: node["parent_node_id"] for node in nodes}
    chain = _ancestors(parent_of, leaf_id)
    chain_set = set(chain)
    by_node = defaultdict(list)
    for call in calls:
        if call["node_id"] in chain_set:
            by_node[call["node_id"]].append(call)
    return [
        call["call_id"]
        for node_id in reversed(chain)
        for call in sorted(by_node[node_id], key=lambda row: row["seq"])
    ]


def share_counts(nodes, calls, retained_leaf_ids):
    """Count retained paths containing each physical call."""
    parent_of = {node["node_id"]: node["parent_node_id"] for node in nodes}
    node_counts = Counter()
    for leaf_id in retained_leaf_ids:
        for node_id in _ancestors(parent_of, leaf_id):
            node_counts[node_id] += 1
    return {call["call_id"]: node_counts[call["node_id"]] for call in calls if node_counts[call["node_id"]]}


def call_weights(nodes, calls, retained_leaf_ids, omega):
    """Average retained descendant rewards for each physical call."""
    parent_of = {node["node_id"]: node["parent_node_id"] for node in nodes}
    node_totals, node_counts = defaultdict(float), Counter()
    for leaf_id in retained_leaf_ids:
        w = omega[leaf_id]
        for node_id in _ancestors(parent_of, leaf_id):
            node_totals[node_id] += w
            node_counts[node_id] += 1
    return {
        call["call_id"]: node_totals[call["node_id"]] / node_counts[call["node_id"]]
        for call in calls if node_counts[call["node_id"]]
    }

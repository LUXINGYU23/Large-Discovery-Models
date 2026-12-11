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


def _aggregate(nodes, retained_leaf_ids, omega=None):
    parent_of = {node["node_id"]: node["parent_node_id"] for node in nodes}
    retained_leaf_ids = list(retained_leaf_ids)
    counts, totals, children, reachable = Counter(retained_leaf_ids), defaultdict(float), Counter(), set()
    if omega is not None:
        for leaf_id in retained_leaf_ids:
            totals[leaf_id] += omega[leaf_id]
    for leaf_id in counts:
        node_id = leaf_id
        while node_id is not None and node_id not in reachable:
            reachable.add(node_id)
            parent = parent_of[node_id]
            if parent is not None:
                children[parent] += 1
            node_id = parent
    ready = [node for node in reachable if children[node] == 0]
    visited = 0
    while ready:
        node = ready.pop()
        visited += 1
        parent = parent_of[node]
        if parent is not None:
            counts[parent] += counts[node]
            totals[parent] += totals[node]
            children[parent] -= 1
            if children[parent] == 0:
                ready.append(parent)
    if visited != len(reachable):
        raise ValueError("cycle detected in research tree")
    return counts, totals


def share_counts(nodes, calls, retained_leaf_ids):
    """Count retained paths containing each physical call."""
    counts, _ = _aggregate(nodes, retained_leaf_ids)
    return {call["call_id"]: counts[call["node_id"]] for call in calls if counts[call["node_id"]]}


def call_weights(nodes, calls, retained_leaf_ids, omega):
    """Average retained descendant rewards for each physical call."""
    counts, totals = _aggregate(nodes, retained_leaf_ids, omega)
    return {call["call_id"]: totals[call["node_id"]] / counts[call["node_id"]]
            for call in calls if counts[call["node_id"]]}

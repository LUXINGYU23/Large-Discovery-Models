"""Shared SQL schema for derived indexes and the task queue."""

TABLES = {
    "snapshots": ("snapshot_id", "case_id source_run round gp_available remaining_evaluations parent_snapshot_id"),
    "episodes": ("episode_id", "run_id case_id snapshot_id group_id path_idx attempt rollout_id status failure "
                 "provider api model served_model reasoning_visibility calls truncated input_tokens output_tokens "
                 "cached_tokens queue_wait_sec wall_sec profile_version code_commit"),
    "groups": ("run_id snapshot_id group_id", "case_id m failure_reward state pool_size selected receipts_ok"),
    "rewards": ("episode_id type", "run_id snapshot_id group_id rollout_id value status n_mc seed utility"),
    "campaigns": ("case_id run_id", "provider api model reasoning_visibility rounds next_round state calls "
                  "input_tokens output_tokens profile_version code_commit"),
    "tasks": ("task_id", "kind run_id provider payload state attempt not_before lease_owner lease_until result"),
}
INTEGER = set("round gp_available remaining_evaluations path_idx attempt calls truncated input_tokens output_tokens "
              "cached_tokens m pool_size receipts_ok rounds next_round n_mc seed".split())
REAL = set("queue_wait_sec wall_sec failure_reward value utility not_before lease_until".split())
JSON = {"payload", "result", "selected"}


def columns(table):
    keys, rest = TABLES[table]
    return keys.split() + rest.split()


def create_schema(conn, postgres=False):
    for table, (keys, rest) in TABLES.items():
        defs = []
        for col in (keys + " " + rest).split():
            typ = "BIGINT" if col in INTEGER else "DOUBLE PRECISION" if col in REAL else "TEXT"
            defs.append(f'"{col}" {typ}')
        if table == "tasks":
            defs.append('"queue_order" BIGSERIAL UNIQUE' if postgres else '"queue_order" INTEGER')
        defs.append("PRIMARY KEY (" + ", ".join(f'"{key}"' for key in keys.split()) + ")")
        conn.execute(f'CREATE TABLE IF NOT EXISTS "{table}" ({", ".join(defs)})')
    conn.execute('CREATE INDEX IF NOT EXISTS episodes_run_id_idx ON episodes (run_id)')
    conn.execute('CREATE INDEX IF NOT EXISTS episodes_snapshot_id_idx ON episodes (snapshot_id)')
    conn.execute('CREATE INDEX IF NOT EXISTS tasks_lease_idx ON tasks (state, kind, not_before)')
    conn.execute('CREATE INDEX IF NOT EXISTS tasks_run_idx ON tasks (run_id)')
    conn.commit()

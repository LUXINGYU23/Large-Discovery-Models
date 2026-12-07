"""Hub records share the ES transaction boundary; session search stores remain separate."""
SCHEMA = """
CREATE TABLE IF NOT EXISTS hub_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS hub_routes (version INTEGER PRIMARY KEY, config TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS hub_sessions (
 id TEXT PRIMARY KEY, method TEXT NOT NULL, run_dir TEXT NOT NULL UNIQUE,
 config TEXT NOT NULL, created_at REAL NOT NULL, summary TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS hub_bindings (
 experiment_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, body_digest TEXT NOT NULL,
 route TEXT NOT NULL, job_id TEXT, cache_hit INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS hub_jobs (
 id TEXT PRIMARY KEY, due REAL NOT NULL, result TEXT, failure TEXT,
 executions INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS hub_batches (
 id TEXT PRIMARY KEY, selection TEXT NOT NULL, manifest TEXT NOT NULL,
 created_at REAL NOT NULL, sent_at REAL);
CREATE TABLE IF NOT EXISTS hub_samples (
 id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, body TEXT NOT NULL,
 receipt TEXT, is_mock INTEGER NOT NULL DEFAULT 0, received_at REAL);
CREATE TABLE IF NOT EXISTS hub_links (
 sample_id TEXT NOT NULL, experiment_id TEXT NOT NULL UNIQUE,
 PRIMARY KEY(sample_id,experiment_id));
CREATE TABLE IF NOT EXISTS hub_receipts (
 experiment_id TEXT PRIMARY KEY, body TEXT NOT NULL, source TEXT NOT NULL, received_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS hub_imports (
 id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, raw TEXT NOT NULL, mapping TEXT NOT NULL,
 created_at REAL NOT NULL, rows INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS hub_audit (
 id INTEGER PRIMARY KEY, event TEXT NOT NULL, body TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS hub_fixtures (
 batch_id TEXT PRIMARY KEY, text TEXT NOT NULL);
"""

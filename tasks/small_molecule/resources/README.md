# Small-Molecule Resources

Versioned evaluator metadata and other redistributable inputs live here.
Generated docking files, caches, trajectories, and reports belong in `../runs/`
and are ignored by Git.

## KRAS G12D Model Metadata

Only the model metadata sidecar and documentation are tracked in Git under
`models/`:

```text
tasks/small_molecule/resources/models/best_g12d_model_metadata.json
```

The `best_g12d_model.joblib` binary artifact itself is **not stored in Git**.
Obtain a trusted external copy (or train one locally), keep the tracked
metadata sidecar beside it, and point real runs at it via `G12D` or
`args.nn-model-path`:

```bash
export G12D=/trusted/path/best_g12d_model.joblib
```

The tracked metadata sidecar records training provenance, split metrics, and
the expected SHA-256 digest:

```text
a4c15c1124eced2e8dc80a18fdf94752da106168209d804002b0defbf63986ed
```

Both `tasks/small_molecule/core/dependencies.py` and the scorer automatically
discover the metadata sidecar beside the joblib file and verify the declared
SHA-256 before loading. See [`models/README.md`](models/README.md) for full
model metrics, usage, and manual verification commands.

Joblib uses pickle-compatible deserialization, which can execute arbitrary
code. A matching checksum verifies integrity, not trust; never load a joblib
artifact from an untrusted source.

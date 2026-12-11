# KRAS G12D Activity Model

This directory tracks the provenance metadata for the reference KRAS G12D
activity model used by the small-molecule task to predict potency from SMILES.

> **Not stored in Git:** `best_g12d_model.joblib` is intentionally **not**
> committed to this repository. Only `best_g12d_model_metadata.json` (training
> provenance, validation metrics, and expected SHA-256) is tracked in Git.
> Mock runs (`config/small_molecule/mock_m1_stratified_oversample.yaml`) do not
> need the binary model file.

## Files

| File | Tracked in Git | Purpose |
| --- | --- | --- |
| [`best_g12d_model_metadata.json`](best_g12d_model_metadata.json) | Yes | Training provenance, metrics, format, and expected SHA-256 digest. |
| `best_g12d_model.joblib` | No (supply externally) | Fitted scikit-learn/joblib regression artifact used for real activity scoring. |

Keep the metadata sidecar beside the `.joblib` file (either place a downloaded
`best_g12d_model.joblib` in this directory without committing it, or copy
`best_g12d_model_metadata.json` alongside your model file). Both
[`tasks/small_molecule/core/objective_nn.py`](../../core/objective_nn.py) and
the real-run preflight discover `<stem>_metadata.json` (or
`<stem>.metadata.json`) automatically and verify the declared SHA-256 digest
before calling `joblib.load`.

## Model Summary

- Target: KRAS G12D direct-assay activity.
- Input: valid molecular SMILES, canonicalized with RDKit before inference.
- Output: predicted `p_activity = pIC50 = 9 - log10(IC50_nM)`; higher values
  indicate greater predicted potency.
- Training data: 3,044 exact-relation, direct-assay records.
- Selected model: `ensemble_nn_ridge_rf`.
- Selection criterion: lowest RMSE among deployable joblib models on the
  scaffold split.
- Scaffold-split performance: RMSE `0.8850`, MAE `0.6543`, R2 `0.7387`, and
  Spearman correlation `0.8651` on 609 test records.

See [`best_g12d_model_metadata.json`](best_g12d_model_metadata.json) for the
complete split definitions, per-assay counts, model ranking, and provenance.

## Supplying the Model Artifact

For published KRAS G12D benchmark runs, obtain the reference
`best_g12d_model.joblib` binary from your release or project artifact mirror
(matching SHA-256 `a4c15c1124eced2e8dc80a18fdf94752da106168209d804002b0defbf63986ed`
in [`best_g12d_model_metadata.json`](best_g12d_model_metadata.json)) and point
`G12D` at it:

```bash
export G12D=/path/to/best_g12d_model.joblib
```

You can also place the downloaded file at the Git-ignored path
`tasks/small_molecule/resources/models/best_g12d_model.joblib`, or pass it
explicitly via `args.nn-model-path` / `--set args.nn-model-path=...`.

> **Custom / alternative targets:** Do **not** substitute the output of
> `tasks/small_molecule/core/activity_modeling/train_g12c_qsar.py` as a KRAS
> G12D benchmark model — that script filters assays for **KRAS G12C** and writes
> `best_model.joblib`. Supplying any custom or differently targeted `.joblib`
> artifact changes the objective and must be reported separately from published
> KRAS G12D results.

## Integrity and Trust

The expected SHA-256 digest declared in `best_g12d_model_metadata.json` is:

```text
a4c15c1124eced2e8dc80a18fdf94752da106168209d804002b0defbf63986ed
```

Verify it manually after copying or downloading the artifact:

```bash
sha256sum /path/to/best_g12d_model.joblib
```

Before deserializing a model with `joblib.load`,
[`tasks/small_molecule/core/objective_nn.py`](../../core/objective_nn.py) reads
the sidecar metadata and rejects the file if the computed SHA-256 does not
match the declared digest.

Joblib uses pickle-compatible deserialization and can execute arbitrary code.
A matching checksum confirms that the file matches the documented artifact; it
does not make an untrusted artifact safe. Load this model only when it came from
a trusted source.

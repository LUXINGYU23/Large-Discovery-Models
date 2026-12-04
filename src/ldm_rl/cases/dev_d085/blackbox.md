# D085 development blackbox image

`ldmrl-blackbox:d085` is a temporary test image derived from
`ldm-discovery-bench100:d085`. It is not an upstream-provided formal blackbox image.
The original image remains the host-only scorer. `scripts/build_agent_image.sh`
removes `/opt/bench` in a temporary derived image, exports its container filesystem,
and imports it as one layer with the original image's environment, working directory,
and command. Deletion therefore does not leave the original files in lower layers.

## Removed paths and basis

The D085 contract identifies `/opt/bench/evaluate.py` as its scorer entry point
(`DS/discovery_suite/scoring.py:16-26`, `DS/discovery_suite/public_contracts.json:459-469`).
The scorer executes in the scientific image (`DS/discovery_suite/scoring.py:43-74`;
`DS/discovery_suite/build_images.py:88-114`). The image's `/opt/bench` contains the
entry point, `reference.json`, and supporting data, code and provenance. Their individual
public/private status is not established by these contracts, so the whole directory is
removed rather than expose scorer support or reference material. Its observed entries are:

- `evaluate.py`, `reference.json`, `mixing.py`, `field_contract.py`, `interfaces.py`;
- `lake-column.json`, `benchmark.json`, `SOURCES.md`, `archive-receipts.json`,
  `source-digests.json`.

No reference file content was read. `case.yaml` declares no public data files; the
public task text remains in `public/task.md` and is supplied with the snapshot. Python,
NumPy, SciPy and the rest of the scientific environment are retained. If upstream
identifies additional data as public, it should be supplied through `public.files` rather
than implicitly exposing the scorer directory.

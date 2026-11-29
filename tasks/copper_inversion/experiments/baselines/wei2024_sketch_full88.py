#!/usr/bin/env python3
"""Run complete sketch-constrained Wei et al. (2024) (B_oracle_sketch, c_sketch=50)
on ALL 88 bodies (validation=16, test_id=48, test_ood=24) across 4 seeds (47, 48, 49, 50),
reusing the 27 already-completed s47 runs from B_oracle_sketch_c50_n16 and cases16_B_c50.

Strictly obeys r2-common.md: <= 16 workers, single-thread BLAS, nice -n 10, network=none.
"""
from __future__ import annotations
import csv, hashlib, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/tmp")
import run_wei2024_full as WF

REL = Path("/Aidata/shared/xingyulu/rsi4geo/private/rsi-r2/release/h12-formal")
CODE = Path("/Aidata/shared/xingyulu/rsi4geo/code/dev-ref3")
EXISTING_B50 = Path("/Aidata/shared/xingyulu/rsi4geo/reports/r2/wei2024_full/B_oracle_sketch_c50_n16")
EXISTING_C16 = Path("/Aidata/shared/xingyulu/rsi4geo/reports/r2/wei2024_full/cases16_B_c50")
OUT_ROOT = Path("/Aidata/shared/xingyulu/rsi4geo/reports/r2/wei2024_full/full88_B_c50")
CASE_TABLE = Path("/tmp/case_table.csv")
IMG = "sha256:f6856385a0da9444b1e5edb5048b2f6081593fe568c3473c2fda524d0c4489f5"

SPLITS = ("validation", "test_id", "test_ood")
SEEDS = (47, 48, 49, 50)
ITER_NUM = 1000
C_SKETCH = 50.0
WORKERS = 16


def load_case_meta() -> dict[tuple[str, int], dict[str, str]]:
    meta = {}
    if CASE_TABLE.is_file():
        with CASE_TABLE.open() as f:
            for r in csv.DictReader(f):
                meta[(r["split"], int(r["case_index"]))] = {
                    "family": r["family"],
                    "modality": r["modality"],
                    "noise": r["noise"],
                }
    return meta


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    meta_by_key = load_case_meta()

    manifests = {
        sp: sorted(json.loads((REL / sp / "manifest.json").read_text())["cases"], key=lambda c: c["parent_id"])
        for sp in SPLITS
    }
    print("Split counts:", {sp: len(v) for sp, v in manifests.items()}, flush=True)

    # Step 1: Pre-copy already-computed s47 results from B_oracle_sketch_c50_n16 and cases16_B_c50
    reused = 0
    for sp in ("test_id", "test_ood"):
        for cidx, entry in enumerate(manifests[sp]):
            cid = entry["case_id"]
            dst = OUT_ROOT / sp / "s47" / cid
            if (dst / "result.json").is_file() and (dst / "pred_mask.npy").is_file():
                continue
            src = None
            if sp == "test_id" and (EXISTING_B50 / cid / "result.json").is_file() and (EXISTING_B50 / cid / "pred_mask.npy").is_file():
                src = EXISTING_B50 / cid
            elif (EXISTING_C16 / f"{sp}_{cid}" / "result.json").is_file() and (EXISTING_C16 / f"{sp}_{cid}" / "pred_mask.npy").is_file():
                src = EXISTING_C16 / f"{sp}_{cid}"
            if src is not None:
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / "result.json", dst / "result.json")
                shutil.copy2(src / "pred_mask.npy", dst / "pred_mask.npy")
                reused += 1
    print(f"Pre-copied {reused} existing s47 results into {OUT_ROOT}", flush=True)

    # Step 2: Prepare deterministic per-body public inputs & 2D sketches once in staging
    staging = Path(tempfile.mkdtemp(prefix="wei_full88_", dir="/tmp"))
    try:
        (staging / "public").mkdir(parents=True)
        (staging / "sketches").mkdir(parents=True)
        shutil.copy2("/tmp/run_wei2024_full.py", staging / "run_wei2024_full.py")
        (staging / "run_wei2024_full.py").chmod(0o644)

        for sp in SPLITS:
            for cidx, entry in enumerate(manifests[sp]):
                cid = entry["case_id"]
                tag = f"{sp}_{cid}"
                shutil.copytree(REL / sp / entry["public"], staging / "public" / tag)
                truth = np.load(REL / sp / entry["truth"] / "truth.npy").astype(float) > 0.0
                fam = meta_by_key.get((sp, cidx), {}).get("family", sp)

                # Deterministic per-body sketch RNG so all 4 seeds see identical 2D expert sketches
                h = int(hashlib.sha256(f"wei2024_sketch_v1:{sp}:{cid}".encode()).hexdigest()[:12], 16)
                rng = np.random.default_rng(h)
                ix, iy, tx, ty = WF._extract_max_area_slices(truth)
                sk_x = WF._mask2d_to_coords(WF._perturb_sketch_2d(tx, rng))
                sk_y = WF._mask2d_to_coords(WF._perturb_sketch_2d(ty, rng))
                np.savez_compressed(
                    staging / "sketches" / f"{tag}.npz",
                    truth=truth,
                    sk_x_coords=sk_x,
                    sk_y_coords=sk_y,
                    ix_slice=np.int32(ix),
                    iy_slice=np.int32(iy),
                    case_id=np.array(cid),
                    family=np.array(fam),
                )

        staging.chmod(0o755)
        for p in staging.rglob("*"):
            p.chmod(0o755 if p.is_dir() else 0o644)

        uid, gid = os.geteuid(), os.getegid()

        # Step 3: Execute seed by seed (clean container per seed, resumable per case)
        for seed in SEEDS:
            tasks = []
            for sp in SPLITS:
                for entry in manifests[sp]:
                    cid = entry["case_id"]
                    dst = OUT_ROOT / sp / f"s{seed}" / cid
                    if (dst / "result.json").is_file() and (dst / "pred_mask.npy").is_file():
                        continue
                    tag = f"{sp}_{cid}"
                    tasks.append((
                        f"/work/public/{tag}",
                        f"/out/{sp}/s{seed}/{cid}",
                        f"/work/sketches/{tag}.npz",
                        int(seed),
                        int(ITER_NUM),
                        float(C_SKETCH),
                        "/baseline",
                    ))

            print(f"\n=== Seed s{seed}: {len(tasks)} pending tasks (out of 88) ===", flush=True)
            if tasks:
                t0 = time.monotonic()
                tfile = staging / f"tasks_s{seed}.json"
                tfile.write_text(json.dumps({"tasks": tasks}))
                tfile.chmod(0o644)
                n_w = min(WORKERS, len(tasks))
                cmd = [
                    "docker", "run", "--rm", "--network", "none",
                    "--cpus", str(n_w),
                    "--user", f"{uid}:{gid}",
                    "-e", "OMP_NUM_THREADS=1",
                    "-e", "OPENBLAS_NUM_THREADS=1",
                    "-e", "MKL_NUM_THREADS=1",
                    "-e", "NUMEXPR_NUM_THREADS=1",
                    "-e", "MPLCONFIGDIR=/tmp/mpl",
                    "-e", "PYTHONPATH=/code",
                    "--mount", f"type=bind,src={CODE},dst=/code,readonly",
                    "--mount", f"type=bind,src={staging},dst=/work,readonly",
                    "--mount", f"type=bind,src={OUT_ROOT},dst=/out",
                    IMG,
                    "python", "-u", "/work/run_wei2024_full.py",
                    "--in-container-manifest", f"/work/tasks_s{seed}.json",
                    "--workers", str(n_w),
                ]
                subprocess.run(cmd, check=True)
                print(f"Seed s{seed} finished in {(time.monotonic() - t0)/60:.1f} min", flush=True)

            # Write per-seed summary immediately
            s_sum = {"seed": seed, "splits": {}}
            for sp in SPLITS:
                ious, secs, accs = [], [], []
                for entry in manifests[sp]:
                    r = json.loads((OUT_ROOT / sp / f"s{seed}" / entry["case_id"] / "result.json").read_text())
                    ious.append(float(r["iou"]))
                    secs.append(float(r.get("wall_s", r.get("elapsed_sec", 0.0))))
                    accs.append(float(r.get("accepts", r.get("accepted", 0))))
                s_sum["splits"][sp] = {
                    "n": len(ious),
                    "mean_iou": float(np.mean(ious)),
                    "mean_sec": float(np.mean(secs)),
                    "mean_accepted": float(np.mean(accs)),
                }
            (OUT_ROOT / f"summary_s{seed}.json").write_text(json.dumps(s_sum, indent=2))
            print(f"Seed s{seed} summary: {json.dumps(s_sum['splits'])}", flush=True)

        # Step 4: Final 4-seed aggregation (ddof=1 SD matching Table 1 & outcomes-runs.csv)
        seed_rows = []
        for seed in SEEDS:
            s_sum = json.loads((OUT_ROOT / f"summary_s{seed}.json").read_text())
            seed_rows.append({
                "seed": seed,
                "validation_iou": s_sum["splits"]["validation"]["mean_iou"],
                "test_id_iou": s_sum["splits"]["test_id"]["mean_iou"],
                "test_ood_iou": s_sum["splits"]["test_ood"]["mean_iou"],
                "test_id_seconds_per_solve": s_sum["splits"]["test_id"]["mean_sec"],
            })

        def m_sd(vals):
            arr = np.asarray(vals, dtype=float)
            return {
                "mean": float(arr.mean()),
                "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            }

        # Per-case 4-seed means for Table 7 breakdown (test_id 48 + test_ood 24)
        slices = {}
        for sp in ("test_id", "test_ood"):
            per_case = []
            for cidx, entry in enumerate(manifests[sp]):
                cid = entry["case_id"]
                ious_c = [
                    float(json.loads((OUT_ROOT / sp / f"s{seed}" / cid / "result.json").read_text())["iou"])
                    for seed in SEEDS
                ]
                m = meta_by_key.get((sp, cidx), {})
                per_case.append({
                    "case_index": cidx,
                    "case_id": cid,
                    "family": m.get("family", ""),
                    "modality": m.get("modality", ""),
                    "noise": m.get("noise", ""),
                    "mean_iou": float(np.mean(ious_c)),
                    "seed_ious": ious_c,
                })
            slices[sp] = {
                "by_family": {
                    fam: float(np.mean([r["mean_iou"] for r in per_case if r["family"] == fam]))
                    for fam in sorted({r["family"] for r in per_case if r["family"]})
                },
                "by_noise": {
                    ns: float(np.mean([r["mean_iou"] for r in per_case if r["noise"] == ns]))
                    for ns in sorted({r["noise"] for r in per_case if r["noise"]})
                },
                "per_case": per_case,
            }

        final_summary = {
            "config": {"scheme": "B_oracle_sketch", "c_sketch": C_SKETCH, "iter_num": ITER_NUM, "seeds": list(SEEDS)},
            "overall": {
                "validation_iou": m_sd([r["validation_iou"] for r in seed_rows]),
                "test_id_iou": m_sd([r["test_id_iou"] for r in seed_rows]),
                "test_ood_iou": m_sd([r["test_ood_iou"] for r in seed_rows]),
                "test_id_seconds_per_solve": m_sd([r["test_id_seconds_per_solve"] for r in seed_rows]),
            },
            "seed_rows": seed_rows,
            "slices": {
                sp: {"by_family": v["by_family"], "by_noise": v["by_noise"]}
                for sp, v in slices.items()
            },
        }
        (OUT_ROOT / "summary.json").write_text(json.dumps(final_summary, indent=2))
        (OUT_ROOT / "per_case_4seeds.json").write_text(json.dumps(slices, indent=2))
        print("\n=== FINAL 4-SEED FULL-88 SUMMARY ===", flush=True)
        print(json.dumps(final_summary, indent=2), flush=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

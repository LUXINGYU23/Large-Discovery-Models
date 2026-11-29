#!/usr/bin/env python3
"""Phase 1: Run Wei et al. (2024) (+ 2D sketches, B_oracle_sketch, c_sketch=50, seed=47)
on the 12 train_s bodies in Docker (12 workers, single-thread BLAS, nice -n 10).

Phase 2: Extract ALL 100 benchmark bodies (train_s 12 + validation 16 + test_id 48 + test_ood 24)
with all 6 columns (truth+boreholes, LDM4Geo, LDM4Geo+baselines, EoH, Layered horizon,
Wei et al. + 2D sketches) into /Aidata/shared/xingyulu/rsi4geo/reports/r2/cases100/.
"""
from __future__ import annotations
import concurrent.futures, csv, hashlib, importlib.util, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

CODE = Path("/Aidata/shared/xingyulu/rsi4geo/code/dev-ref3")
sys.path.insert(0, str(CODE))
sys.path.insert(0, "/tmp")

import run_wei2024_full as WF
from tasks.copper_inversion.v2.data import read_problem
from tasks.copper_inversion.v2 import baselines as B
from tasks.copper_inversion.v2 import lit_baselines as LB

REL = Path("/Aidata/shared/xingyulu/rsi4geo/private/rsi-r2/release/h12-formal")
PID_SCR = Path("/Aidata/shared/xingyulu/rsi4geo/private/rsi-r2-h12-1bdf3e674e9143e8")
PID_WSL = Path("/Aidata/shared/xingyulu/rsi4geo/private/rsi-r2-h12-529b4364ed6f09a2")
WEI_FULL88 = Path("/Aidata/shared/xingyulu/rsi4geo/reports/r2/wei2024_full/full88_B_c50")
OUT_CASES100 = Path("/Aidata/shared/xingyulu/rsi4geo/reports/r2/cases100")
IMG = "sha256:f6856385a0da9444b1e5edb5048b2f6081593fe568c3473c2fda524d0c4489f5"

SPLITS = ("train_s", "validation", "test_id", "test_ood")


def to_mask(arr) -> np.ndarray:
    a = np.asarray(arr)
    return a if a.dtype == bool else (a.astype(float) > 0.0)


def calc_iou(pred: np.ndarray, truth: np.ndarray) -> float:
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(truth, dtype=bool)
    u = int(np.sum(p | t))
    return float(int(np.sum(p & t)) / u) if u > 0 else 0.0


def load_solver(sel_dir: Path):
    sel = json.loads((sel_dir / "selection.json").read_text())
    sha = sel["selected_sha256"]
    src = sel_dir / "candidates" / sha / "solver.py"
    spec = importlib.util.spec_from_file_location(f"s_{sha[:12]}", str(src))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.solve


def run_solve(fn, prob, seed=47) -> np.ndarray:
    budget = {"wall_time_seconds": 30.0, "seed": seed, "max_cpu_seconds": 30.0}
    res = fn(prob, budget, seed)
    if isinstance(res, dict):
        mask = res.get("model", res.get("occupancy", res.get("mask", res.get("prediction"))))
    else:
        mask = res
    return to_mask(mask)


def load_metadata():
    by_cid = {}
    strata_p = REL / "strata.csv"
    if strata_p.is_file():
        with strata_p.open(newline="") as f:
            for r in csv.DictReader(f):
                by_cid[r["case_id"].strip()] = {
                    "family": r["family"].strip(),
                    "modality": r["modality"].strip(),
                    "noise": r["noise"].strip(),
                }
    by_sp_idx = {}
    ct_p = Path("/tmp/case_table.csv")
    if ct_p.is_file():
        with ct_p.open(newline="") as f:
            for r in csv.DictReader(f):
                by_sp_idx[(r["split"].strip(), int(r["case_index"]))] = {
                    "family": r["family"].strip(),
                    "modality": r["modality"].strip(),
                    "noise": r["noise"].strip(),
                }
    return by_cid, by_sp_idx


# Global worker solver cache
_WORKER_SOLVERS = None


def _init_worker():
    global _WORKER_SOLVERS
    lh_fn = getattr(LB, "layered_horizon_default", getattr(B, "layered_horizon", None))
    _WORKER_SOLVERS = {
        "pred_ldm_scratch_std":  load_solver(PID_SCR / "selection/M1/ldm4geo-s104/full"),
        "pred_ldm_withbase_std": load_solver(PID_WSL / "selection/WS/ldm4geo-s803/full"),
        "pred_eoh_valrisk":      load_solver(PID_SCR / "selection/LLM4AD/llm4ad_eoh-s404/full"),
        "pred_layered_horizon":  lh_fn,
    }


def _extract_one(item):
    sp, cidx, entry, fam, mod_meta, noise_meta = item
    cid = entry["case_id"]
    out_path = OUT_CASES100 / f"{sp}_{cidx:02d}.npz"
    prob = read_problem(REL / sp / entry["public"])
    truth = to_mask(np.load(REL / sp / entry["truth"] / "truth.npy"))

    drill_pts, drill_labs, drill_hids = [], [], []
    out_pts, out_labs = [], []
    label_err = 0.0
    for obs in prob["observations"]:
        kind = obs.get("name", obs.get("kind", ""))
        le = float(obs.get("label_error", 0.0) or 0.0)
        if le > label_err:
            label_err = le
        if "outcrop" in kind:
            out_pts.append(np.asarray(obs["points"], dtype=np.float32))
            out_labs.append(np.asarray(obs["labels"], dtype=np.float32))
        else:
            drill_pts.append(np.asarray(obs["points"], dtype=np.float32))
            drill_labs.append(np.asarray(obs["labels"], dtype=np.float32))
            drill_hids.append(np.asarray(obs["groups"], dtype=np.int32))

    drill_points = np.concatenate(drill_pts, axis=0) if drill_pts else np.zeros((0, 3), np.float32)
    drill_labels = np.concatenate(drill_labs, axis=0) if drill_labs else np.zeros((0,), np.float32)
    drill_hole_ids = np.concatenate(drill_hids, axis=0) if drill_hids else np.zeros((0,), np.int32)
    has_outcrop = len(out_pts) > 0 and sum(len(x) for x in out_pts) > 0
    outcrop_points = np.concatenate(out_pts, axis=0) if has_outcrop else np.zeros((0, 3), np.float32)
    outcrop_labels = np.concatenate(out_labs, axis=0) if has_outcrop else np.zeros((0,), np.float32)
    noisy = (label_err > 0.0) or (noise_meta == "noisy")
    mod = "drill_outcrop" if has_outcrop else (mod_meta or "drill")

    preds = {}
    for k, fn in _WORKER_SOLVERS.items():
        preds[k] = run_solve(fn, prob, seed=47)

    # Load Wei et al. (2024) (+ 2D sketches, s47, c_sketch=50)
    wei_path = WEI_FULL88 / sp / "s47" / cid / "pred_mask.npy"
    assert wei_path.is_file(), f"Missing Wei mask: {wei_path}"
    preds["pred_wei2024"] = to_mask(np.load(wei_path))

    ious = {k: round(calc_iou(v, truth), 6) for k, v in preds.items()}
    domain_mask = np.asarray(prob["domain_mask"], dtype=bool)
    forbidden_mask = np.asarray(prob["forbidden_mask"], dtype=bool)
    feasible_mask = domain_mask & ~forbidden_mask

    np.savez_compressed(
        out_path,
        split=np.array(sp),
        case_index=np.int32(cidx),
        case_id=np.array(cid),
        family=np.array(fam),
        modality=np.array(mod),
        noisy=np.bool_(noisy),
        label_error=np.float32(label_err),
        shape=np.asarray(prob["shape"], dtype=np.int32),
        origin=np.asarray(prob["origin"], dtype=np.float32),
        spacing=np.asarray(prob["spacing"], dtype=np.float32),
        domain_mask=domain_mask,
        forbidden_mask=forbidden_mask,
        feasible_mask=feasible_mask,
        truth=truth,
        drill_points=drill_points,
        drill_labels=drill_labels,
        drill_hole_ids=drill_hole_ids,
        has_outcrop=np.bool_(has_outcrop),
        outcrop_points=outcrop_points,
        outcrop_labels=outcrop_labels,
        ious_json=np.array(json.dumps(ious, sort_keys=True)),
        **preds,
    )
    return {
        "file": out_path.name,
        "split": sp,
        "case_index": cidx,
        "case_id": cid,
        "family": fam,
        "modality": mod,
        "noisy": bool(noisy),
        "ious": ious,
    }


def main() -> int:
    t_all = time.monotonic()
    OUT_CASES100.mkdir(parents=True, exist_ok=True)
    by_cid, by_sp_idx = load_metadata()

    manifests = {
        sp: sorted(json.loads((REL / sp / "manifest.json").read_text())["cases"], key=lambda c: c["parent_id"])
        for sp in SPLITS
    }
    print("Split counts:", {sp: len(v) for sp, v in manifests.items()}, flush=True)

    # Phase 1: Run Wei et al. (+ 2D sketches, c_sketch=50, s47) on train_s (12 bodies)
    train_tasks = []
    staging = Path(tempfile.mkdtemp(prefix="wei_train12_", dir="/tmp"))
    try:
        (staging / "public").mkdir(parents=True)
        (staging / "sketches").mkdir(parents=True)
        shutil.copy2("/tmp/run_wei2024_full.py", staging / "run_wei2024_full.py")
        (staging / "run_wei2024_full.py").chmod(0o644)

        for cidx, entry in enumerate(manifests["train_s"]):
            cid = entry["case_id"]
            dst = WEI_FULL88 / "train_s" / "s47" / cid
            if (dst / "result.json").is_file() and (dst / "pred_mask.npy").is_file():
                continue
            tag = f"train_s_{cid}"
            shutil.copytree(REL / "train_s" / entry["public"], staging / "public" / tag)
            truth = to_mask(np.load(REL / "train_s" / entry["truth"] / "truth.npy"))
            fam = by_cid.get(cid, {}).get("family", entry.get("family", "train_s"))
            h = int(hashlib.sha256(f"wei2024_sketch_v1:train_s:{cid}".encode()).hexdigest()[:12], 16)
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
            train_tasks.append((
                f"/work/public/{tag}",
                f"/out/train_s/s47/{cid}",
                f"/work/sketches/{tag}.npz",
                47,
                1000,
                50.0,
                "/baseline",
            ))

        if train_tasks:
            print(f"Phase 1: Running Wei et al. (+ 2D sketches) on {len(train_tasks)} train_s bodies...", flush=True)
            t1 = time.monotonic()
            staging.chmod(0o755)
            for p in staging.rglob("*"):
                p.chmod(0o755 if p.is_dir() else 0o644)
            tfile = staging / "tasks_train12.json"
            tfile.write_text(json.dumps({"tasks": train_tasks}))
            tfile.chmod(0o644)
            uid, gid = os.geteuid(), os.getegid()
            n_w = min(16, len(train_tasks))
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
                "--mount", f"type=bind,src={WEI_FULL88},dst=/out",
                IMG,
                "python", "-u", "/work/run_wei2024_full.py",
                "--in-container-manifest", "/work/tasks_train12.json",
                "--workers", str(n_w),
            ]
            subprocess.run(cmd, check=True)
            print(f"Phase 1 finished in {(time.monotonic() - t1)/60:.1f} min!", flush=True)
        else:
            print("Phase 1: All 12 train_s Wei et al. masks already cached!", flush=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    # Phase 2: Extract all 100 bodies in parallel (16 workers)
    items = []
    for sp in SPLITS:
        for cidx, entry in enumerate(manifests[sp]):
            cid = entry["case_id"]
            meta = by_sp_idx.get((sp, cidx)) or by_cid.get(cid) or {}
            fam = meta.get("family", entry.get("family", "unknown"))
            mod = meta.get("modality", entry.get("modality", "drill"))
            ns = meta.get("noise", "clean")
            items.append((sp, cidx, entry, fam, mod, ns))

    print(f"Phase 2: Extracting {len(items)} cases with 16 workers...", flush=True)
    t2 = time.monotonic()
    records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=16, initializer=_init_worker) as ex:
        for rec in ex.map(_extract_one, items):
            records.append(rec)
            print(
                f"  {rec['file']:16s} {rec['family']:12s} "
                f"ldm={rec['ious']['pred_ldm_scratch_std']:.3f} "
                f"wb={rec['ious']['pred_ldm_withbase_std']:.3f} "
                f"eoh={rec['ious']['pred_eoh_valrisk']:.3f} "
                f"lh={rec['ious']['pred_layered_horizon']:.3f} "
                f"wei={rec['ious']['pred_wei2024']:.3f}",
                flush=True,
            )

    (OUT_CASES100 / "manifest_100.json").write_text(json.dumps(records, indent=2))
    print(f"\nPhase 2 finished in {(time.monotonic() - t2):.1f}s! Total wall: {(time.monotonic() - t_all)/60:.1f} min", flush=True)
    for sp in SPLITS:
        sub = [r for r in records if r["split"] == sp]
        means = {k: round(float(np.mean([r["ious"][k] for r in sub])), 4) for k in sub[0]["ious"]}
        fams = {f: sum(1 for r in sub if r["family"] == f) for f in sorted({r["family"] for r in sub})}
        print(f"SPLIT {sp:10s} (n={len(sub):2d}) fams={fams} means={means}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

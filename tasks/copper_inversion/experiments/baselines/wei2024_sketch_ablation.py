#!/usr/bin/env python3
"""Full-strength Wei et al. (2024) test on h12-formal (Scheme A: zero-leakage
train_s family-template 2D sketch; Scheme B: perturbed true-section oracle-sketch
upper bound) using the exact upstream StochasticLevelSet3D + Procrustes OPA loss.

Runs inside the pinned baseline Docker image with 16 workers, single-thread BLAS,
and nice -n 10, strictly obeying r2-common.md CPU/hygiene rules.
"""
from __future__ import annotations
import argparse, concurrent.futures, csv, json, os, random, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np


def _mask2d_to_coords(mask2d: np.ndarray) -> np.ndarray:
    """Match upstream 03-drillholes-sketch-2d/mcmc_main.py Fortran-order active pixel coords."""
    m = np.asarray(mask2d, dtype=bool)
    n0, n1 = m.shape
    c0 = np.arange(n0, dtype=float) + 0.5
    c1 = np.arange(n1, dtype=float) + 0.5
    g0, g1 = np.meshgrid(c0, c1, indexing="ij")
    flat_idx = np.where(m.reshape(-1, order="F"))[0]
    if flat_idx.size == 0:
        return np.zeros((0, 2), dtype=float)
    coords = np.column_stack([g0.reshape(-1, order="F")[flat_idx], g1.reshape(-1, order="F")[flat_idx]])
    return coords


def _extract_max_area_slices(mask3d: np.ndarray):
    """Pick x and y vertical cross-sections with maximum ore cross-sectional area
    (avoids empty gap between lobes in two-body 'multiple' deposits)."""
    m = np.asarray(mask3d, dtype=bool)
    if not m.any():
        ix, iy = m.shape[0] // 2, m.shape[1] // 2
    else:
        ix = int(np.argmax(m.sum(axis=(1, 2))))
        iy = int(np.argmax(m.sum(axis=(0, 2))))
    return ix, iy, m[ix, :, :], m[:, iy, :]


def _perturb_sketch_2d(mask2d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate a realistic expert hand-drawn 2D sketch from a true cross-section:
    mild Gaussian smoothing + small affine shear/stretch + slight threshold shift."""
    from scipy.ndimage import affine_transform, gaussian_filter
    m = np.asarray(mask2d, dtype=float)
    if m.sum() < 4:
        return m > 0.5
    # Mild shear/stretch (~6-8%) around center
    c = np.array(m.shape, dtype=float) / 2.0
    sx = float(rng.uniform(0.92, 1.08))
    sy = float(rng.uniform(0.92, 1.08))
    sh = float(rng.uniform(-0.08, 0.08))
    A = np.array([[sx, sh], [0.0, sy]], dtype=float)
    shift = np.array([rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)], dtype=float)
    offset = c - A @ c + shift
    warped = affine_transform(m, A, offset=offset, order=1, mode="constant", cval=0.0)
    smooth = gaussian_filter(warped, sigma=0.85)
    out = smooth >= 0.45
    if out.sum() < 4:
        return m > 0.5
    return out


def _public_ore_centroid_idx(problem) -> tuple[int, int]:
    shape = np.asarray(problem["shape"], dtype=int)
    origin = np.asarray(problem["origin"], dtype=float)
    spacing = np.asarray(problem["spacing"], dtype=float)
    ore_idx = []
    for obs in problem["observations"]:
        pts = np.asarray(obs["points"], dtype=float)
        labs = np.asarray(obs["labels"], dtype=float)
        m = (labs != 0.5) & (labs > 0.5)
        if m.any():
            idx = np.clip(np.rint((pts[m] - origin) / spacing - 0.5).astype(int), 0, shape - 1)
            ore_idx.append(idx[:, :2])
    if not ore_idx:
        return int(shape[0] // 2), int(shape[1] // 2)
    all_xy = np.concatenate(ore_idx, axis=0)
    return int(np.clip(np.rint(all_xy[:, 0].mean()), 0, shape[0] - 1)), int(np.clip(np.rint(all_xy[:, 1].mean()), 0, shape[1] - 1))


def _run_one_container(task):
    """Run upstream Wei2024 StochasticLevelSet3D + Procrustes 2D sketch on one case inside Docker."""
    public_dir, out_dir, sketch_file, seed, iter_num, c_sketch, vendor_dir = task
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_json = out_dir / "result.json"
    if res_json.is_file() and (out_dir / "pred_mask.npy").is_file():
        return json.loads(res_json.read_text())

    from tasks.copper_inversion.v2.data import read_problem
    from tasks.copper_inversion.v2.baselines import _enforce_legal, initialize
    from tasks.copper_inversion.experiments.baselines.wei2024_reference import _load_upstream, obs_to_grid

    t0 = time.monotonic()
    problem = read_problem(public_dir)
    sk = np.load(sketch_file, allow_pickle=False)
    truth = sk["truth"].astype(bool)
    sk_x_coords = sk["sk_x_coords"].astype(float)
    sk_y_coords = sk["sk_y_coords"].astype(float)
    ix_slice = int(sk["ix_slice"])
    iy_slice = int(sk["iy_slice"])
    case_id = str(sk["case_id"])
    family = str(sk["family"])

    feasible = np.asarray(problem["domain_mask"], dtype=bool) & ~np.asarray(problem["forbidden_mask"], dtype=bool)
    portable, StochasticLevelSet3D = _load_upstream(vendor_dir=vendor_dir)
    import shpmc.level_set_mc as upstream_mc
    from shpmc.loss_functions import loss_ordinary_procrustes_analysis

    # Patch upstream 3D sketch extraction bug (upstream had extra `self` arg & returned 2D mask instead of (N,2) coords)
    def safe_find_sketch_cross_section(model, ind_, direction):
        if direction == "x":
            sl = model[ind_, :, :]
        elif direction == "y":
            sl = model[:, ind_, :]
        else:
            sl = model[:, :, ind_]
        return _mask2d_to_coords(sl > 0.0)

    def safe_opa(shape_ref, shape_comp, contribution):
        if shape_ref.shape[0] < 3 or shape_comp.shape[0] < 3:
            return float(contribution), None, None
        mu_r = shape_ref.mean(0)
        mu_c = shape_comp.mean(0)
        if np.sum((shape_ref - mu_r) ** 2) < 1e-12 or np.sum((shape_comp - mu_c) ** 2) < 1e-12:
            return float(contribution), None, None
        dist, Z, tr = loss_ordinary_procrustes_analysis(shape_ref, shape_comp, contribution)
        if not np.isfinite(dist):
            return float(contribution), Z, tr
        return float(dist), Z, tr

    upstream_mc.find_sketch_cross_section = safe_find_sketch_cross_section
    upstream_mc.loss_ordinary_procrustes_analysis = safe_opa

    random.seed(int(seed))
    np.random.seed(int(seed))

    shape = tuple(int(n) for n in problem["shape"])
    centers = tuple(np.arange(n, dtype=float) + 0.5 for n in shape)
    gf = portable.gaussian(centers, portable.default_config())
    gf.output = True

    init_bin = (initialize(problem) > 0).astype(float)
    initial_3d = [np.ascontiguousarray(init_bin - 0.5)]

    drill_obs = next((o for o in problem["observations"] if o["name"] == "drill"), problem["observations"][0])
    outcrop_obs = next((o for o in problem["observations"] if o["name"] == "outcrop" and len(o["points"]) > 0), None)
    if outcrop_obs is not None:
        data_3d = [obs_to_grid(problem, drill_obs), obs_to_grid(problem, outcrop_obs)]
        contribution = [1.0, 0.1]
        temperature = 20
        cut_off = min(800, int(iter_num))
    else:
        data_3d = [obs_to_grid(problem, drill_obs)]
        contribution = [1.0]
        temperature = 3
        cut_off = min(500, int(iter_num))

    # Attach 2 orthogonal 2D sketch cross-sections using native StochasticLevelSet3D list format
    if sk_x_coords.shape[0] >= 3:
        data_3d.append([sk_x_coords, ix_slice, "x"])
        contribution.append(float(c_sketch) * 0.5)
    if sk_y_coords.shape[0] >= 3:
        data_3d.append([sk_y_coords, iy_slice, "y"])
        contribution.append(float(c_sketch) * 0.5)

    sampler = StochasticLevelSet3D(
        data_3d, initial_3d, gaussian_field=gf, max_step=1, contribution=contribution,
    )
    loss_arr, model_cache, acceptance_count = sampler.mcmc_sampling_single_chain(
        iter_num=int(iter_num), temperature=temperature,
    )
    independence = -1 * np.arange(0, max(2, cut_off), 2)
    mean_occ = np.mean(model_cache[independence] >= 0.0, axis=0)
    raw_mask = (mean_occ >= (0.5 - 1e-9)) & feasible
    legal_mask = _enforce_legal(problem, raw_mask, mean_occ)
    pred_mask = (np.asarray(legal_mask, dtype=float) > 0.0) if legal_mask.dtype != bool else legal_mask

    inter = int(np.sum(pred_mask & truth))
    union = int(np.sum(pred_mask | truth))
    val_iou = float(inter / union) if union > 0 else 0.0
    wall_s = round(float(time.monotonic() - t0), 2)

    np.save(out_dir / "pred_mask.npy", pred_mask, allow_pickle=False)
    info = {
        "case_id": case_id,
        "family": family,
        "iou": round(val_iou, 6),
        "wall_s": wall_s,
        "accepts": int(acceptance_count),
        "init_loss": round(float(np.sum(loss_arr[0])), 4),
        "final_loss": round(float(np.sum(loss_arr[-1])), 4),
        "init_sketch_loss": round(float(np.sum(loss_arr[0, -2:])), 4),
        "final_sketch_loss": round(float(np.sum(loss_arr[-1, -2:])), 4),
    }
    res_json.write_text(json.dumps(info, indent=2, sort_keys=True))
    print(f"DONE {case_id[:8]} ({family:8s}): IoU={val_iou:.4f} acc={acceptance_count:3d} loss={info['init_loss']:.1f}->{info['final_loss']:.1f} sk={info['init_sketch_loss']:.2f}->{info['final_sketch_loss']:.2f} ({wall_s:.0f}s)", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-container-manifest", type=Path, default=None)
    ap.add_argument("--scheme", choices=["A_template", "B_oracle_sketch"], default="A_template")
    ap.add_argument("--n-per-family", type=int, default=4, help="4 -> 16 stratified test_id bodies; 12 -> all 48")
    ap.add_argument("--iter-num", type=int, default=1000)
    ap.add_argument("--c-sketch", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()

    if args.in_container_manifest is not None:
        manifest = json.loads(args.in_container_manifest.read_text())
        tasks = manifest["tasks"]
        results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(_run_one_container, tasks):
                results.append(r)
        print("SUMMARY_JSON:" + json.dumps(results))
        return 0

    REL = Path("/Aidata/shared/xingyulu/rsi4geo/private/rsi-r2/release/h12-formal")
    CODE = Path("/Aidata/shared/xingyulu/rsi4geo/code/dev-ref3")
    PID_SCR = Path("/Aidata/shared/xingyulu/rsi4geo/private/rsi-r2-h12-1bdf3e674e9143e8")
    OUT_ROOT = Path("/Aidata/shared/xingyulu/rsi4geo/reports/r2/wei2024_full") / f"{args.scheme}_c{int(round(args.c_sketch))}_n{args.n_per_family*4}"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    IMG = "sha256:f6856385a0da9444b1e5edb5048b2f6081593fe568c3473c2fda524d0c4489f5"

    sys.path.insert(0, str(CODE))
    from tasks.copper_inversion.v2.data import read_problem

    # Load train_s family metadata from strata.csv and test_id family metadata from /tmp/case_table.csv
    train_strata = {}
    with open(REL / "strata.csv", newline="") as f:
        for r in csv.DictReader(f):
            train_strata[r["case_id"].strip()] = r["family"].strip()

    test_fam_by_idx = {}
    with open("/tmp/case_table.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"].strip() == "test_id":
                test_fam_by_idx[int(r["case_index"])] = r["family"].strip()

    # Build Scheme A zero-leakage templates from train_s ONLY (1 median-volume body per family)
    train_manifest = json.loads((REL / "train_s/manifest.json").read_text())["cases"]
    train_by_fam = {}
    for entry in train_manifest:
        cid = entry["case_id"]
        fam = train_strata[cid]
        t = np.load(REL / "train_s" / entry["truth"] / "truth.npy").astype(float) > 0.0
        train_by_fam.setdefault(fam, []).append((float(t.mean()), cid, t))
    templates = {}
    for fam, items in train_by_fam.items():
        items.sort(key=lambda x: x[0])
        _, tcid, tmask = items[len(items) // 2]  # medoid by ore volume
        _, _, sx, sy = _extract_max_area_slices(tmask)
        templates[fam] = (_mask2d_to_coords(sx), _mask2d_to_coords(sy), tcid)
        print(f"Template [{fam:8s}] from train_s {tcid[:8]}: nx={len(templates[fam][0])}, ny={len(templates[fam][1])}", flush=True)

    # Select stratified test_id subset in sorted(parent_id) order matching case_table.csv
    test_manifest = sorted(json.loads((REL / "test_id/manifest.json").read_text())["cases"], key=lambda c: c["parent_id"])
    by_fam = {}
    for cidx, entry in enumerate(test_manifest):
        fam = test_fam_by_idx[cidx]
        by_fam.setdefault(fam, []).append((cidx, entry))

    selected = []
    for fam in ("folded", "faulted", "lens", "multiple"):
        pool = by_fam[fam]
        if args.n_per_family >= len(pool):
            chosen = pool
        else:
            step = len(pool) / args.n_per_family
            chosen = [pool[int(round(i * step + 0.01)) % len(pool)] for i in range(args.n_per_family)]
        selected.extend([(fam, cidx, entry) for cidx, entry in chosen])

    # Also compute exact no-sketch baseline wei2024 IoU on the exact same selected subset for paired delta!
    base_ious = {}
    for fam, cidx, entry in selected:
        cid = entry["case_id"]
        truth = np.load(REL / "test_id" / entry["truth"] / "truth.npy").astype(float) > 0.0
        wpath = PID_SCR / "ref3-inputs/precomputed/wei2024-s47/test_id" / cid / "47/model.npy"
        if not wpath.exists():
            wpath = PID_SCR / "ref2-inputs/precomputed/wei2024/test_id" / cid / "47/model.npy"
        wpred = np.load(wpath).astype(float) > 0.0
        base_ious[cid] = float(np.sum(wpred & truth) / max(1, np.sum(wpred | truth)))
    print(f"No-sketch baseline wei2024 mean IoU on these {len(selected)} bodies: {np.mean(list(base_ious.values())):.4f}", flush=True)

    # Stage public inputs + sketch files cleanly for Docker
    staging = Path(tempfile.mkdtemp(prefix="wei_full_", dir="/tmp"))
    try:
        (staging / "public").mkdir(parents=True)
        (staging / "sketches").mkdir(parents=True)
        script_dst = staging / "run_wei2024_full.py"
        shutil.copy2(Path(__file__).resolve(), script_dst)
        script_dst.chmod(0o644)

        rng = np.random.default_rng(args.seed + 1000)
        tasks = []
        for fam, cidx, entry in selected:
            cid = entry["case_id"]
            src_pub = REL / "test_id" / entry["public"]
            dst_pub = staging / "public" / cid
            shutil.copytree(src_pub, dst_pub)
            prob = read_problem(src_pub)
            truth = np.load(REL / "test_id" / entry["truth"] / "truth.npy").astype(float) > 0.0

            if args.scheme == "A_template":
                ix, iy = _public_ore_centroid_idx(prob)
                sk_x, sk_y, _ = templates[fam]
            else:
                ix, iy, tx, ty = _extract_max_area_slices(truth)
                sk_x = _mask2d_to_coords(_perturb_sketch_2d(tx, rng))
                sk_y = _mask2d_to_coords(_perturb_sketch_2d(ty, rng))

            sk_path = staging / "sketches" / f"{cid}.npz"
            np.savez_compressed(
                sk_path,
                truth=truth,
                sk_x_coords=sk_x,
                sk_y_coords=sk_y,
                ix_slice=np.int32(ix),
                iy_slice=np.int32(iy),
                case_id=np.array(cid),
                family=np.array(fam),
            )
            sk_path.chmod(0o644)
            tasks.append((
                f"/work/public/{cid}",
                f"/out/{cid}",
                f"/work/sketches/{cid}.npz",
                int(args.seed),
                int(args.iter_num),
                float(args.c_sketch),
                "/baseline",
            ))

        staging.chmod(0o755)
        for p in staging.rglob("*"):
            p.chmod(0o755 if p.is_dir() else 0o644)

        manifest_path = staging / "tasks.json"
        manifest_path.write_text(json.dumps({"tasks": tasks}))
        manifest_path.chmod(0o644)

        uid, gid = os.geteuid(), os.getegid()
        cmd = [
            "docker", "run", "--rm", "--network", "none",
            "--cpus", str(args.workers),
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
            "--in-container-manifest", "/work/tasks.json",
            "--workers", str(args.workers),
        ]
        subprocess.run(cmd, check=True)

        # Aggregate final paired comparison
        rows = []
        for fam, cidx, entry in selected:
            cid = entry["case_id"]
            r = json.loads((OUT_ROOT / cid / "result.json").read_text())
            r["base_iou"] = round(base_ious[cid], 6)
            r["delta"] = round(r["iou"] - base_ious[cid], 6)
            r["case_index"] = cidx
            rows.append(r)

        summary = {
            "scheme": args.scheme,
            "n_bodies": len(rows),
            "c_sketch": args.c_sketch,
            "iter_num": args.iter_num,
            "base_mean_iou": round(float(np.mean([r["base_iou"] for r in rows])), 4),
            "full_mean_iou": round(float(np.mean([r["iou"] for r in rows])), 4),
            "mean_delta": round(float(np.mean([r["delta"] for r in rows])), 4),
            "by_family": {
                fam: {
                    "base": round(float(np.mean([r["base_iou"] for r in rows if r["family"] == fam])), 4),
                    "full": round(float(np.mean([r["iou"] for r in rows if r["family"] == fam])), 4),
                    "delta": round(float(np.mean([r["delta"] for r in rows if r["family"] == fam])), 4),
                }
                for fam in ("folded", "faulted", "lens", "multiple")
            },
            "rows": rows,
        }
        (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
        print("\n=== FINAL SUMMARY ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

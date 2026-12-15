# D813 — HCP $\alpha$-Ti $[1\bar{2}10]$ $34.02^\circ$ $(1\ 0\ \bar{1}\ 6)$ $2\times 1$ Supercell Grand-Canonical Grain Boundary Phase Reconstruction

## Scientific Problem
High-angle grain boundaries in hexagonal close-packed (HCP) titanium undergo **period-doubled, grand-canonical interfacial phase reconstructions (complexions)** that break the $1\times 1$ bicrystal translational periodicity along $x$ and rearrange the core atomic topology and density across an energy barrier that traps conventional $\gamma$-surface minimization in a high-energy metastable basin (Chen et al., *Nature Communications* 15, 7049, 2024).

Your objective is to **MINIMIZE** the relaxed 0 K grain boundary excess energy $E_{\text{gb}}$ (**J/m²**) of the symmetric tilt $[1\bar{2}10]$ $34.02^\circ$ $(1\ 0\ \bar{1}\ 6)$ HCP $\alpha$-Ti bicrystal in a **$2\times 1$ supercell** ($L_x = 2 L_{x,\text{unit}} = 31.859561$ Å, $L_y = 2.930500$ Å) modeled with the Hennig et al. (2008) spline-MEAM interatomic potential in **LAMMPS** (`min_style cg`, `minimize 1e-15 1e-15 100000 100000`).

## Fixed Bicrystal Architecture & Starter Baseline
- Unit-cell bulk slabs are provided read-only at `/workspace/inputs/public/POSCAR_SUBSTRATE_1` and `/workspace/inputs/public/POSCAR_SUBSTRATE_2` ($L_{x,\text{unit}} = 15.929781$ Å, $L_y = 2.930500$ Å, `94` atoms each), along with machine-readable specifications at `/workspace/inputs/public/public_spec.json`.
- The verifier replicates both slabs **$2\times 1$ along $x$** ($L_x = 31.859561$ Å) and locks the outer bulk crystallographic orientations:
  - Lower bulk slab: all `144` atoms of the $2\times 1$ lower grain with $z < 26.5$ Å (outer 20 Å held fixed in 3D during relaxation).
  - Upper bulk slab: all `142` atoms of the $2\times 1$ upper grain with $z_{\text{local}} > 8.5$ Å, translated rigidly by $(dx \bmod L_x,\ dy \bmod L_y,\ dz_{\text{sep}})$ (outer 20 Å relaxes rigidly in $z$ with zero net force).
- Inside the grand-canonical core ($z \in [26.0,\ dz_{\text{sep}} + 9.0]$ Å), you freely design both the **total number of core Ti atoms** (`65 <= N_core <= 115`) and their **individual 3D coordinates across both half-cells of the $2\times 1$ supercell**, enabling period-doubled ($2\times 1$) and grand-canonical ($\Delta N \ne 0$) interfacial phase transitions!
- **Conventional $\gamma$-surface Starter Baseline ($S_0$)**: Pristine $2\times 1$ bicrystal (`N_core = 90`, `376` total atoms), achieving **`E_gb = 0.589770 J/m²`**.

## Candidate Format (`/workspace/candidate.json`)
```json
{
  "dx": 2.654963,
  "dy": 0.976833,
  "dz_sep": 35.330624,
  "core_atoms": [[x1, y1, z1], ...]
}
```
- `dx` $\in [0, 31.859561]$ Å, `dy` $\in [0, 2.930500]$ Å, `dz_sep` $\in [33.5, 37.5]$ Å.
- `core_atoms`: `65` to `115` finite 3D Ti coordinates `[x, y, z]` with `26.0 <= z <= dz_sep + 9.0` Å.
- Physical guardrails enforced by the verifier:
  - Initial $r_{\min,\text{init}} \ge 1.00$ Å; Post-relaxation $r_{\min,\text{final}} \ge 2.20$ Å;
  - No delamination / voids: max adjacent $z$-gap in GB region $\le 2.60$ Å, min coordination number ($r \le 3.50$ Å including $y$-PBC images) $\ge 8$;
  - $E_{\text{gb}} \in [0.05, 5.0]$ J/m².

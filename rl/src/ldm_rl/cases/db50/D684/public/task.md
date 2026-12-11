# D684: Official `invrs-gym` Integrated Silicon Photonics Broadband $\text{TE}_0 \to \text{TE}_1$ Mode Converter (`Ceviche` 2D FDFD + `imageruler` 80 nm)

## Scientific Background
Compact, broadband integrated silicon-photonics **spatial mode converters** are a foundational benchmark for foundry-constrained nanophotonic inverse design, introduced in **Schubert, Cheung, Williamson, Spyra & Alexander, *ACS Photonics* 9(7), 2327–2336 (2022), DOI: `10.1021/acsphotonics.2c00313`** (`google-research/ceviche-challenges`), cross-validated across solvers in **Chen et al., *JOSA B* 41(2), A161–A176 (2024), DOI: `10.1364/JOSAB.506412`** (`NanoComp/photonics-opt-testbed/waveguide_mode_converter`), and hosted on **`invrs-gym` & `invrs-io/leaderboard` (Schubert, arXiv:2410.24132, DOI: `10.48550/arXiv.2410.24132`)** with **92 official multi-team submissions** (`ianwilliamson`, `oskooi`/Meep, `rahulkpadhy`/PhoTOS).

Within a compact **$1.6 \times 1.6\,\mu\text{m}$** silicon-on-insulator design region (`160 × 160` grid at `10 nm/px`, silicon slab permittivity $\varepsilon = 12.25$, oxide cladding permittivity $\varepsilon = 2.25$), a $400\text{ nm}$ input waveguide (entering at row `i = 0`, cols `j = 60..99`) launches the symmetric fundamental guided mode ($\text{TE}_0$), and the patterned silicon structure must convert it across **six O-band wavelengths** (`1265, 1270, 1275, 1285, 1290, 1295 nm`) into the antisymmetric second-order guided mode ($\text{TE}_1$) exiting the $400\text{ nm}$ output waveguide (at row `i = 159`, cols `j = 60..99`) with minimal back-reflection ($|S_{11}|^2$) and maximal conversion ($|S_{21}|^2$).

## Official Objective & Near-Ceiling Scale
Submit the **full official binary pixel grid** of shape `(160, 160)` to `/workspace/candidate.json` (mirrored spec at `/workspace/inputs/public/public_spec.json` when mounted). There is **no restricted low-dimensional subspace**: any binary `160 × 160` silicon mask meeting the official 80 nm lithography rule is simulated verbatim by the exact official `invrs-io/leaderboard` verifier (`invrs-gym==1.6.2`, `ceviche-challenges==1.0.2`, 64-bit JAX CPU, `imageruler==0.3.0`).

The official `invrs-gym` `eval_metric` $m \in (-\infty, 1.0]$ measures the worst-case normalized margin across all 6 wavelengths against the $-20\text{ dB}$ reflection target ($|S_{11}|^2 \le 0.01$) and $-0.5\text{ dB}$ conversion target ($|S_{21}|^2 \ge 10^{-0.05} \approx 0.891251$):

```text
m = min_{lambda in [1265,1270,1275,1285,1290,1295] nm} min(
        1.0 - |S11(lambda)|^2 / 0.01,
        (|S21(lambda)|^2 - 10^(-0.05)) / (1.0 - 10^(-0.05))
    )
```

Notice $m = 0$ corresponds to meeting both optical specifications across all 6 wavelengths, and $m = 1.0$ is the ideal lossless physical ceiling ($|S_{11}|^2 = 0, |S_{21}|^2 = 1$). Because the official 80 nm leaderboard champion already exceeds $m = 0.85$, the scalar objective uses the Discovery-Bench Near-Ceiling unbounded log-residual scale:

```text
objective = -log10(max(1.0 - m, 1e-15))   [MAXIMIZE]
```

where meeting spec ($m = 0$) gives `objective = 0.0`, and every factor-of-10 reduction in worst-case defect $(1 - m)$ adds `+1.0` with no upper saturation.

You have **no local FDFD simulator or verifier** inside the agent container.

## Exact JSON Format (Lossless Row-Band RLE of the Full `160 × 160` Binary Grid)
Write a single UTF-8 JSON object to `/workspace/candidate.json` with **sole key** `"bands"`:

```json
{
  "bands": [
    [n_rows, first_bit, [run_1, run_2, ...]],
    ...
  ]
}
```

- Each entry `[n_rows, first_bit, runs]` specifies `n_rows` identical consecutive rows along propagation axis $i \in [0, 159]$ (`sum(n_rows) == 160`, each `n_rows >= 1` integer, at most `160` bands).
- Within each row along transverse axis $j \in [0, 159]$, `first_bit` is `0` (oxide cladding) or `1` (silicon slab), and `runs` is a list of positive integers (`sum(runs) == 160`) giving alternating run lengths starting from `first_bit`.
- Note on waveguide ports: row `i = 0` connects to the 400 nm input waveguide at `j = 60..99` (silicon = `1`, cladding = `0` elsewhere) and row `i = 159` connects to the 400 nm output waveguide at `j = 60..99`. Because $\text{TE}_0$ is even in $j$ and $\text{TE}_1$ is odd in $j$, a symmetric geometry (`arr[:, j] == arr[:, 159 - j]`) yields **zero** mode conversion; asymmetric silicon features are physically required.
- Python helper to convert any `(160, 160)` binary NumPy array `arr` (`0`/`1`) into `candidate.json`:
  ```python
  def encode_bands(arr):
      H, W = arr.shape
      bands, i = [], 0
      while i < H:
          row, j = arr[i], i + 1
          while j < H and (arr[j] == row).all():
              j += 1
          first = int(row[0])
          runs, cur, cnt = [], first, 1
          for b in row[1:]:
              b = int(b)
              if b == cur: cnt += 1
              else: runs.append(cnt); cur, cnt = b, 1
          runs.append(cnt)
          bands.append([j - i, first, runs])
          i = j
      return {"bands": bands}
  ```

## Hard Fabrication Constraints (Strictly Enforced by Verifier)
Any candidate violating any rule below is rejected as **`Infeasible`** (`valid = 0`):
1. Strict JSON object with sole key `"bands"`, no duplicate keys, no `NaN`/`Inf`, no booleans where integers are required, max file size 256 KiB.
2. Exact grid dimensions: `sum(n_rows) == 160`, every band's `sum(runs) == 160`, every `n_rows >= 1`, `run >= 1`, `first_bit in {0, 1}`.
3. **Official `invrs-gym` 80 nm lithography rule (`imageruler 0.3.0`)**: evaluated with non-periodic boundary conditions `periodic=(False, False)`, the binary mask must satisfy BOTH:
   - **`minimum_width >= 8` pixels** ($\ge 80\text{ nm}$ silicon feature width)
   - **`minimum_spacing >= 8` pixels** ($\ge 80\text{ nm}$ cladding gap spacing)
4. Strictly binary material distribution (`binarization_degree == 1.0`, guaranteed by `{0, 1}` encoding).

## Disclosed Starter Baseline ($x_{S_0}$, $r = 0.0$) & Published Frontier Target ($H$, $r = 1.0$)
- **Starter Baseline ($x_{S_0}$, textbook 3-band asymmetric step-widened multimode waveguide, `mw = 9 px`, `ms = 9 px`)**:
  ```json
  {"bands": [[40, 0, [60, 40, 60]], [80, 0, [40, 60, 60]], [40, 0, [60, 40, 60]]]}
  ```
  - Official Verifier score: **`objective = -0.902996`** (raw `eval_metric = -6.998276`, $S_{21,\min} = 0.1302$, $S_{11,\max} = 0.0083$, $r = 0.0$).
- **Official `invrs-io/leaderboard` Published Frontier Target ($H$, $r = 1.0$)**:
  - **`objective = 0.834418`** (raw `eval_metric = 0.853586`, `minimum_width = 8 px`, `minimum_spacing = 8 px`, `binarization_degree = 1.0`, strictest published champion across all 77 feasible 80 nm submissions on `invrs-io/leaderboard/challenges/ceviche_mode_converter`).
  - The champion mask $x_H$ is strictly withheld in the external verifier. Surpassing $H$ ($r > 1.01$, i.e. raw `eval_metric > 0.8593` under strict `imageruler >= 80 nm`) constitutes a verifiable open scientific discovery (`Unknown unknowns`).

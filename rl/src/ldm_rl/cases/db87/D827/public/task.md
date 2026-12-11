# D827: Superconducting Coupled 3-Level Transmon Qutrit Robust 2-Qubit CZ Gate Optimal Control (`QuTiP`)

## Scientific Problem
Design smooth, bandwidth-limited 4 GS/s arbitrary waveform generator (AWG) microwave and flux control pulses for **two capacitively coupled 3-level superconducting transmon qutrits** ($3 \times 3 = 9$-dimensional Hilbert space including the $|2\rangle$ non-computational leakage states) to synthesize an **exact 2-qubit entangling Controlled-Z (`CZ`) gate** in $T_g = 40\text{ ns}$ that is **simultaneously robust** to realistic microwave amplitude calibration drift ($\pm 2\%$) and quasistatic flux/detuning noise ($\pm 1.5\text{ MHz}$).

In realistic superconducting hardware operating in the straddling regime ($|\Delta| < |\alpha|$, with $\alpha_1/2\pi = -310\text{ MHz}$, $\alpha_2/2\pi = -330\text{ MHz}$, $\Delta_1/2\pi = +150\text{ MHz}$, $g/2\pi = 12\text{ MHz}$), fast 40 ns gates suffer from severe $|11\rangle \leftrightarrow |20\rangle / |02\rangle$ leakage, dressed $ZZ$ crosstalk, and AC-Stark single-qubit phase errors. Suppressing coherent errors AND leakage across all 5 hardware noise points simultaneously requires precise coordinated multi-channel pulse shaping (`u1x, u1y, u2x, u2y, dz1`).

## Design Specification
Read `/workspace/inputs/public/public_spec.json` for exact Hamiltonian parameters, sampling grid, noise ensemble, and baseline pulse:
- **5 AWG control channels × 12 sine harmonics = 60 continuous parameters**:
  $$u_m(t_n) = \sum_{k=1}^{12} c_{m,k} \sin\!\left(\frac{\pi k t_n}{T_g}\right), \qquad t_n = (n + 0.5)\,\Delta t,\; n = 0,\dots,159,\; \Delta t = 0.25\text{ ns}$$
  - `u1x`, `u1y`: in-phase & quadrature (DRAG) microwave drives on Transmon 1 (`MHz`)
  - `u2x`, `u2y`: in-phase & quadrature (DRAG) microwave drives on Transmon 2 (`MHz`)
  - `dz1`: fast Z-flux frequency detuning on Transmon 1 (`MHz`)
- **Target unitary**: Exact canonical $\mathrm{CZ} = \mathrm{diag}(1, 1, 1, -1)$ on $\{|00\rangle, |01\rangle, |10\rangle, |11\rangle\}$ (up to global phase only; **no** free post-hoc single-qubit $Z$ phases).
- **Hard physical & hardware constraints**:
  1. Peak microwave drive amplitude $\max_t |u_{1x}(t)|, |u_{1y}(t)|, |u_{2x}(t)|, |u_{2y}(t)| \le 80.0\text{ MHz}$.
  2. Peak flux excursion $\max_t |dz_1(t)| \le 350.0\text{ MHz}$.
  3. Worst-case computational subspace leakage $\max_s L_1(M_s) = \max_s \bigl(1 - \tfrac{1}{4}\mathrm{Tr}(M_s^\dagger M_s)\bigr) \le 0.05$ across all 5 hardware noise points.

## Objective
**Maximize** the number of fault-tolerance nines of **robust average gate fidelity**:
$$J = -\log_{10}\!\left(\frac{1}{5} \sum_{s=1}^{5} \bigl(1 - F_{\text{avg}}(M_s)\bigr)\right)$$
where $F_{\text{avg}}(M_s) = \frac{\mathrm{Tr}(M_s^\dagger M_s) + |\mathrm{Tr}(U_{\mathrm{CZ}}^\dagger M_s)|^2}{20}$.
- Canonical 1-harmonic smooth flux CZ baseline (`S0`): $J = 0.162123$ (mean infidelity `0.6885`, max leakage `0.0035`).

## Required Output
Write a strict JSON object to `/workspace/candidate.json` (no NaN/Infinity, no extra keys):
```json
{
  "u1x": [12 floats in MHz],
  "u1y": [12 floats in MHz],
  "u2x": [12 floats in MHz],
  "u2y": [12 floats in MHz],
  "dz1": [12 floats in MHz]
}
```

# D919: 5.5 GHz 130nm BSIM4.8.2 2-Stage Cascode RF LNA & Matching Network across 3 PVT Corners (ngspice, 32D)

## Scientific Problem
Co-design all **32 continuous transistor dimensions, bias mirrors, inductive-degeneration/inter-stage/output passive LC matching elements, and tank damping resistors** of a **5.5 GHz (`5.15–5.85 GHz` UNII band) 2-stage 130nm BSIM4.8.2 Level-54 RF Low-Noise Amplifier (LNA)** with realistic finite-Q on-chip spiral inductors ($Q_L = 12$ at 5.5 GHz) and MIM capacitors ($Q_C = 45$) across **3 PVT corners**:
- `TT` (`27 °C`, `VDD = 1.80 V`, `vth0 = 0.38 V`, `u0 = 0.042 m²/V·s`)
- `FF` (`-40 °C`, `VDD = 1.98 V`, `vth0 = 0.33 V`, `u0 = 0.047 m²/V·s`)
- `SS` (`125 °C`, `VDD = 1.62 V`, `vth0 = 0.43 V`, `u0 = 0.037 m²/V·s`)

## Decision Variables (`lna_params`: length 32)
Write `/workspace/candidate.json` with a single key `"lna_params"` (array of 32 finite floats strictly within the box bounds in `/workspace/inputs/public/public_spec.json`).

## Hard Constraints (must hold simultaneously across ALL 3 PVT corners)
1. **In-band Forward Gain (`5.15–5.85 GHz`)**: $\min |S_{21}| \ge 18.0\text{ dB}$
2. **In-band Gain Flatness**: $S_{21,\max} - S_{21,\min} \le 2.5\text{ dB}$
3. **Input & Output Return Loss (`5.15–5.85 GHz`, $Z_0 = 50\,\Omega$)**: $\max |S_{11}| \le -10.0\text{ dB}$ and $\max |S_{22}| \le -10.0\text{ dB}$
4. **Reverse Isolation (`5.15–5.85 GHz`)**: $\max |S_{12}| \le -25.0\text{ dB}$
5. **IEEE Spot Noise Figure (`5.15–5.85 GHz`, ref $T_0 = 290\text{ K}$)**: $\max \text{NF} \le 2.8\text{ dB}$
6. **Wideband Unconditional Rollett Stability (`2.0–10.0 GHz`)**: $\min K \ge 1.25$ and $\max |\Delta| \le 0.90$
7. **DC Power & Die Inductance Budget**: $P_{\text{dc}} \le 20.0\text{ mW}$ and total spiral inductance $\sum L \le 16.0\text{ nH}$

## Objective (maximize)
Worst-corner **IEEE RF LNA Figure of Merit (FoM)** evaluated via compiled `ngspice-39` (`.op` + 2-port `.ac` + `.noise`):
$$\text{FoM}_{\text{LNA}} = \min_{c \in \{\text{TT,FF,SS}\}}\frac{|S_{21,\min,c}|_{\text{lin}} \cdot 5.5}{(F_{\max,c} - 1)\,P_{\text{dc},c}[\text{mW}]}$$
- **Baseline (`S0`)**: `FoM = 4.2183` (reward `0.0`).
- **Reward `1.0`** corresponds to the hidden multi-corner Pareto frontier.

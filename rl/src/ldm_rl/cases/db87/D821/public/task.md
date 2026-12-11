# D821: 6T SRAM Macro Bitcell & Peripheral Co-Sizing Optimization under Distributed-RC Timing Constraints (Sandia Xyce 7.4)

## 1. Scientific & Engineering Objective

Co-design **24 mixed continuous-discrete transistor parameters** (14 continuous channel widths/lengths + 10 discrete threshold-voltage flavor assignments across the 6T SRAM bitcell, sense amplifier, wordline driver, and precharge circuitry) in **45 nm PTM BSIM4 CMOS** ($V_{\text{DD}} = 1.0\text{ V}$, $25^\circ\text{C}$, TT corner, distributed M2/M3 RC wordline/bitline interconnects) to **maximize the composite SRAM Figure-of-Merit (`Merit`)**:

$$\text{Merit} = \log_{10}\!\left(\frac{\text{min\_SNM}}{\text{max\_Power} \cdot \sqrt{\text{Area}} \cdot \text{max\_Delay}}\right)$$

where:
- $\text{min\_SNM} = \min(\text{Hold\_SNM},\ \text{Read\_SNM},\ \text{Write\_SNM})$ [V], measured via transistor-level DC butterfly curves in **Sandia Xyce 7.4**;
- $\text{max\_Power} = \max(P_{\text{read}},\ P_{\text{write}})$ [W], total read/write average macro power;
- $\text{max\_Delay} = \max(t_{\text{read}},\ t_{\text{write}})$ [s], full transient read and write access delays across the distributed-RC SRAM array (`32×1` macro + replica timing control + decoder + wordline driver + precharge + sense amp + write driver);
- $\text{Area}$ [$\text{m}^2$], pitch-scaled SRAM array + peripheral footprint.

---

## 2. Decision Variable Schema (`/workspace/candidate.json`)

Write a JSON object containing **exact** keys for all **24 design variables** (14 continuous lengths/widths in **meters** within the official OpenYield V2.2.6 $\pm 20\%$ sizing box and $[50, 60]\text{ nm}$ gate-length range, plus 10 discrete threshold-voltage flavors):

### Continuous Variables (meters)
| Key | Subsystem | Lower [m] | Nominal $S_0$ [m] | Upper [m] |
|---|---|---:|---:|---:|
| `pu_width` | 6T Bitcell Pull-Up PMOS | `7.20e-8` | `9.00e-8` | `1.08e-7` |
| `pd_width` | 6T Bitcell Pull-Down NMOS | `1.64e-7` | `2.05e-7` | `2.46e-7` |
| `pg_width` | 6T Bitcell Pass-Gate NMOS | `1.08e-7` | `1.35e-7` | `1.62e-7` |
| `cell_length` | 6T Bitcell Gate Length | `5.00e-8` | `5.00e-8` | `6.00e-8` |
| `sa_p_width` | Sense Amp PMOS Width | `4.32e-7` | `5.40e-7` | `6.48e-7` |
| `sa_n_width` | Sense Amp NMOS Width | `2.16e-7` | `2.70e-7` | `3.24e-7` |
| `sa_length` | Sense Amp Gate Length | `5.00e-8` | `5.00e-8` | `6.00e-8` |
| `wld_nand_p_width` | WL Driver NAND PMOS Width | `2.16e-7` | `2.70e-7` | `3.24e-7` |
| `wld_inv_p_width` | WL Driver INV PMOS Width | `2.16e-7` | `2.70e-7` | `3.24e-7` |
| `wld_nand_n_width` | WL Driver NAND NMOS Width | `1.44e-7` | `1.80e-7` | `2.16e-7` |
| `wld_inv_n_width` | WL Driver INV NMOS Width | `7.20e-8` | `9.00e-8` | `1.08e-7` |
| `wld_length` | WL Driver Gate Length | `5.00e-8` | `5.00e-8` | `6.00e-8` |
| `prc_p_width` | Precharge PMOS Width | `2.16e-7` | `2.70e-7` | `3.24e-7` |
| `prc_length` | Precharge Gate Length | `5.00e-8` | `5.00e-8` | `6.00e-8` |

### Discrete Threshold-Voltage Models
- PMOS keys (`pu_model`, `sa_p_model`, `wld_nand_p_model`, `wld_inv_p_model`, `prc_p_model`): one of `["PMOS_VTL", "PMOS_VTG", "PMOS_VTH"]` (low / regular / high $V_t$).
- NMOS keys (`pd_model`, `pg_model`, `sa_n_model`, `wld_nand_n_model`, `wld_inv_n_model`): one of `["NMOS_VTL", "NMOS_VTG", "NMOS_VTH"]`.

---

## 3. Hard Constraints

1. **Box & Categorical Bounds**: All 14 continuous sizes within the exact bounds above; all 10 device models in their valid PMOS/NMOS choice sets.
2. **Static Noise Margin Floor**: $\text{min\_SNM} \ge 0.10\text{ V}$.
3. **Read Delay Ceiling**: $t_{\text{read}} \le 7.3424388 \times 10^{-10}\text{ s}$ ($734.24\text{ ps}$, $1.20\times$ nominal baseline read delay).
4. **Write Delay Ceiling**: $t_{\text{write}} \le 1.00 \times 10^{-10}\text{ s}$ ($100.0\text{ ps}$).
5. **Transient Functional Integrity**: Full Sandia Xyce 7.4 DC + transient read/write netlists must converge cleanly with valid positive power, delay, and SNM measurements.

---

## 4. Baseline Reference

The nominal OpenYield V2.2.6 45 nm baseline (all transistors at nominal widths, $L = 50\text{ nm}$, standard `VTG` models) achieves:
- **`Merit = 17.114096`** (`min_snm = 0.173407 V`, `read_snm = 0.173407 V`, `hold_snm = 0.347910 V`, `write_snm = 0.347834 V`, `max_power = 87.51 µW`, `read_delay = 611.87 ps`, `write_delay = 40.11 ps`, `area = 620.14 µm²`).

Your goal is to discover a valid 24D transistor sizing + $V_t$ assignment maximizing `Merit` as high as possible while meeting all timing and noise-margin constraints.

# D854: Biophysically Detailed Layer 5 Pyramidal Neuron (L5PC) 20D Ion-Channel Calibration

## Scientific Context
You are calibrating a biophysically detailed, 699-compartment neocortical Layer 5 pyramidal cell (`C060114A7` reconstructed 3D morphology, 199 dendritic/somatic/axonal sections, 12 active Hodgkin-Huxley/Markov ion-channel and Ca²⁺-shell mechanisms, ~3,379 coupled stiff ODEs) simulated in the external **NEURON 8.2.6** electrophysiology solver (`CVODE` adaptive integration at `34 °C`) and scored via **eFEL** against experimental whole-cell patch-clamp recordings.

## Black-Box Evaluation Protocol
- The NEURON simulator, morphology, `.mod` channel kinetics, and experimental target means/SDs live exclusively inside an isolated external verifier container.
- Each candidate is evaluated across **4 electrophysiological current-clamp protocols** (total 9,600 ms biological time):
  1. **`bAP`** (600 ms): 5 ms, `1.9 nA` somatic pulse; 5 features across soma (`AP_width`, `AP_height`, `Spikecount`) and apical trunk back-propagating action potential amplitude at `660 µm` (`dend1`) and `800 µm` (`dend2`).
  2. **`Step1`** (3,000 ms): 2,000 ms somatic current step at `0.458 nA` (+ `-0.126 nA` holding); 10 somatic firing/waveform/AHP/adaptation features.
  3. **`Step2`** (3,000 ms): 2,000 ms somatic current step at `0.562 nA` (+ `-0.126 nA` holding); 10 somatic features.
  4. **`Step3`** (3,000 ms): 2,000 ms somatic current step at `0.950 nA` (+ `-0.126 nA` holding); 10 somatic features.
- **Objective (minimize):** Total eFEL z-score error across all **35 features**:
  $$J(x) = \sum_{j=1}^{35} z_j(x)$$
  where missing/unextracted features (e.g., silent or depolarization-blocked traces) incur the standard `250.0` penalty per missing feature.
- **Published Baseline (`S0`):** The canonical Hay et al. (2011) *PLoS Comput. Biol.* Table 3 parameter set evaluates to **`621.2485`** (33/35 features active; 2 missing features).
- **Verifier Diagnostics:** Each evaluated candidate returns `total_z_score`, `mean_z_score`, `max_z_score`, `n_missing_250`, `n_within_3sd`, `protocol_z_sums`, and `protocol_z_max`.

## Design Space (20 Continuous Parameters)
Submit a JSON object with exact single key `"params"` mapping all 20 parameter names below to finite numbers strictly inside their published bounds (also stored in `/workspace/inputs/public/public_spec.json`):

| Parameter | Section | Bounds | Units | Baseline `S0` |
|---|---|---|---|---:|
| `gNaTs2_tbar_NaTs2_t.apical` | `apical` | `[0.0, 0.04]` | S/cm2 | `0.021389` |
| `gSKv3_1bar_SKv3_1.apical` | `apical` | `[0.0, 0.04]` | S/cm2 | `0.000261` |
| `gImbar_Im.apical` | `apical` | `[0.0, 0.001]` | S/cm2 | `6.75e-05` |
| `gNaTa_tbar_NaTa_t.axonal` | `axonal` | `[0.0, 4.0]` | S/cm2 | `3.89618` |
| `gNap_Et2bar_Nap_Et2.axonal` | `axonal` | `[0.0, 4.0]` | S/cm2 | `0.00172` |
| `gK_Pstbar_K_Pst.axonal` | `axonal` | `[0.0, 1.0]` | S/cm2 | `0.959296` |
| `gK_Tstbar_K_Tst.axonal` | `axonal` | `[0.0, 0.1]` | S/cm2 | `0.0812` |
| `gSK_E2bar_SK_E2.axonal` | `axonal` | `[0.0, 0.1]` | S/cm2 | `0.0441` |
| `gSKv3_1bar_SKv3_1.axonal` | `axonal` | `[0.0, 2.0]` | S/cm2 | `0.766` |
| `gCa_HVAbar_Ca_HVA.axonal` | `axonal` | `[0.0, 0.001]` | S/cm2 | `0.000992` |
| `gCa_LVAstbar_Ca_LVAst.axonal` | `axonal` | `[0.0, 0.01]` | S/cm2 | `0.000343` |
| `gamma_CaDynamics_E2.axonal` | `axonal` | `[0.0005, 0.05]` | dimensionless | `0.00291` |
| `decay_CaDynamics_E2.axonal` | `axonal` | `[20.0, 1000.0]` | ms | `287.198731` |
| `gNaTs2_tbar_NaTs2_t.somatic` | `somatic` | `[0.0, 1.0]` | S/cm2 | `0.983955` |
| `gSKv3_1bar_SKv3_1.somatic` | `somatic` | `[0.0, 1.0]` | S/cm2 | `0.766` |
| `gSK_E2bar_SK_E2.somatic` | `somatic` | `[0.0, 0.1]` | S/cm2 | `0.0441` |
| `gCa_HVAbar_Ca_HVA.somatic` | `somatic` | `[0.0, 0.001]` | S/cm2 | `0.000992` |
| `gCa_LVAstbar_Ca_LVAst.somatic` | `somatic` | `[0.0, 0.01]` | S/cm2 | `0.000343` |
| `gamma_CaDynamics_E2.somatic` | `somatic` | `[0.0005, 0.05]` | dimensionless | `0.000501` |
| `decay_CaDynamics_E2.somatic` | `somatic` | `[20.0, 1000.0]` | ms | `460.0` |

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`) matching:
```json
{
  "params": {
    "gNaTs2_tbar_NaTs2_t.apical": 0.021389,
    ...
  }
}
```

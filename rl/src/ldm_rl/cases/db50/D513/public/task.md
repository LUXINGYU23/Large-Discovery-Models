## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`, and `rdkit` for SMILES validation/descriptors) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# Organic Photovoltaic Non-Fullerene Acceptor Design for PCDTBT (D513)

Design a synthesizable, closed-shell neutral organic **non-fullerene electron acceptor** (submitted as a SMILES string) for the **NeurIPS 2023 Tartarus OPV Acceptor (`pce_pcdtbt_sas`)** benchmark (Nigam et al., *NeurIPS* 2023). Unlike `D512`, the molecule must serve as an electron acceptor paired with a **PCDTBT polymer donor** ($\text{HOMO}_{\text{PCDTBT}} = -5.5\text{ eV}$, requiring $\text{LUMO}_{\text{cal}} \le -3.9\text{ eV}$ for efficient charge transfer while maximizing $V_{\text{oc}}$ and $J_{\text{sc}}$):

$$\text{score}(\text{SMILES}) = \text{PCE}_{\text{PCDTBT}}(\%) - \text{SAScore}.$$

## Hard chemical constraints
- Single connected neutral closed-shell organic molecule (`6 <= heavy atoms <= 65`, formal charge `0`, zero radicals, elements in `{H, B, C, N, O, F, Si, P, S, Cl, Se, Br}`).
- Valid GFN0-xTB & GFN2-xTB convergence with physical calibrated HOMO–LUMO gap $\ge 0.4\text{ eV}$.

## Local evaluation
Submit your candidate to `/workspace/candidate.json`; the external Harbor verifier runs the official evaluator after submission.

## Submission contract
Write UTF-8 JSON to `/workspace/candidate.json` with sole key `"smiles"` containing a valid SMILES string.

## Reference & published SOTA
- Baseline (`reward = 0.0`): Published median positive-PCE acceptor from `hce.csv` (`B = 13.1690`).
- Published SOTA (`reward = 1.0`): Published top closed-shell acceptor from `hce.csv` (`H = 29.4581`).

## Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
The verified feasible starting design below anchors `r = 0` under the Discovery-Bench v2.0 Baseline-seeded DMTA protocol (also mirrored under `starter_baseline_candidate` in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "smiles": "c1sc(-c2cnc(s2)-c2sc(-c3ccccc3)c3nccnc23)c2cc[se]c12"
}
```

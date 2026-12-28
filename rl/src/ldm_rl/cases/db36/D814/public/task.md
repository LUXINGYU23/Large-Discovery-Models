# D814 — Morita–Baylis–Hillman (MBH) Tertiary Amine Organocatalyst De Novo Quantum Transition-State Design

## Scientific Problem

Design a single, neutral, synthetically accessible **nucleophilic tertiary amine organocatalyst** (`candidate.json`) that **MINIMIZES** the rate-determining transition-state activation barrier $E_a$ (**kcal/mol**) of the **Morita–Baylis–Hillman (MBH)** reaction between *p*-nitrobenzaldehyde and methyl acrylate in methanol (Seumer, Kirschner Solberg, Fernández & Jensen, *Angew. Chem. Int. Ed.* 62, e202218565, 2023).

In methanol, the rate-determining step is the **methanol-assisted proton-transfer transition state (TS3)** from the $\alpha$-carbon of the zwitterionic catalyst–acrylate–aldehyde adduct to the oxyanion enolate. The external isolated quantum-chemistry verifier automatically:
1. Attaches your catalyst's nucleophilic aliphatic tertiary amine nitrogen to the conserved TS3 reaction core (`ts3_dummy.sdf`, 34 substrate+methanol atoms);
2. Performs multi-conformer **GFN2-xTB 6.8.0 (GBSA methanol)** geometry optimization of both the free catalyst and the constrained TS3 complex, strictly verifying full covalent bond-graph conservation (no unintended proton transfer or bond cleavage);
3. Computes the ab initio **meta-GGA DFT + implicit SMD(methanol)** activation barrier using **`PySCF 2.15.1` (`RI-r²SCAN/def2-SVP` with `def2-universal-jfit` + `SMD(methanol)`)**:

$$E_a = \big(E_{\text{DFT+SMD}}(\text{TS3-cat}) - E_{\text{DFT+SMD}}(\text{cat})\big) - E_{\text{sub,ref}} \quad [\text{kcal/mol}]$$

This objective is a pure physical reaction barrier (**zero custom weights, zero empirical slope**).

## Starter Baseline ($S_0$)
- **DABCO** (`1,4-diazabicyclo[2.2.2]octane`, `{"smiles": "C1CN2CCN1CC2"}`): **`Ea = 21.351 kcal/mol`**.
- Note: Standard textbook nucleophilic amine improvements (such as quinuclidine) lower the barrier only modestly; achieving dramatic rate acceleration requires discovering **bifunctional catalyst architectures** where a sterically unhindered nucleophilic tertiary amine cooperates with secondary non-covalent interactions (such as intramolecular hydrogen-bond donors, dipoles, or electrostatic stabilization) that selectively stabilize the polar zwitterionic TS3 relative to the free catalyst.

## Output Format (`/workspace/candidate.json`)
```json
{
  "smiles": "C1CN2CCN1CC2"
}
```
- Strict JSON object with **exactly one key** `"smiles"` (non-empty string $\le 256$ chars, no extra/duplicate keys).
- Read `/workspace/inputs/public/public_spec.json` for all machine-readable bounds and forbidden motif classes.

## Hard Physical & Chemical Guardrails
1. **Identity & Elements**: Single neutral covalent molecule (no salts, counterions, formal charges, zwitterions, radicals, or explicit isotopes); elements strictly in `{H, C, N, O, F, S, Cl}`.
2. **Catalyst Size, Synthesis & Solubility**:
   - $70.0 \le \text{MW} \le 320.0\ \text{Da}$, $6 \le N_{\text{heavy}} \le 22$
   - $\text{SA score} \le 3.5$ (RDKit Ertl–Schuffenhauer), rotatable bonds $\le 10$, $\text{Wildman–Crippen LogP} \le 4.5$
3. **Mandatory Nucleophilic Catalytic Center**:
   - Must contain at least one **aliphatic tertiary amine** (`[#7X3;H0;D3;!a;!$(N-C=O);!$(N-S=O);!$(N=*);!$(N#*);!+1]`).
4. **MBH Medium Compatibility Exclusions**:
   - No carboxylic/sulfonic/sulfinic acids, aldehydes, acyl/sulfonyl halides, anhydrides, isocyanates/isothiocyanates, peroxides, `N-N` or `N-O` bonds, alkynes, strained 3-membered rings, fused/bridged/spiro 4-membered rings (monocyclic 4-membered rings such as azetidines are permitted), free thiols/thiocarbonyls, acyclic Michael enones, amidines/guanidines, nitriles, hemiacetals/aminals/gem-diols, aliphatic chlorides/bromides/iodides, carbonate esters (`[OX2][CX3](=[OX1])[OX2]`), or trifluoromethanesulfonamides (`[NX3][SX4](=[OX1])(=[OX1])[CX4](F)(F)F`).
5. **Post-Optimization TS3 Geometry Integrity**:
   - Every covalent bond in both free catalyst and TS3 must satisfy $0.75 \le d / d_{\text{cov}} \le 1.30$ (no proton transfer or bond cleavage), minimum non-bonded heavy-atom distance $\ge 1.75\ \text{\AA}$, and conserved TS3 proton-shuttle distances $d(\text{C1-H11}) \in [1.25, 1.50]\ \text{\AA}$, $d(\text{H11-O29}) \in [1.15, 1.40]\ \text{\AA}$.
   - Both PySCF `RI-r²SCAN/def2-SVP + SMD(methanol)` SCF solves must converge cleanly, with $E_a \in [5.0, 50.0]$ kcal/mol.
